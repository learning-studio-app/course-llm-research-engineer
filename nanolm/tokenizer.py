"""Byte-level BPE tokenizer trained on the bundled public-domain corpus."""

from __future__ import annotations

import collections
from collections.abc import Sequence
from dataclasses import dataclass
import importlib.resources
import pathlib
from typing import Any


def load_corpus(path: str | pathlib.Path | None = None) -> str:
  """Loads the bundled public-domain text corpus (or an explicit path)."""
  if path is not None:
    text = pathlib.Path(path).read_text(encoding='utf-8')
  else:
    local_path = pathlib.Path(__file__).with_name('corpus.txt')
    if local_path.is_file():
      text = local_path.read_text(encoding='utf-8')
    elif __package__:
      text = (
          importlib.resources.files(__package__)
          .joinpath('corpus.txt')
          .read_text(encoding='utf-8')
      )
    else:
      raise FileNotFoundError(f'Could not locate corpus.txt next to {__file__}')
  lines = [line for line in text.splitlines() if not line.startswith('#')]
  return '\n'.join(lines).strip()


def split_corpus(text: str, val_fraction: float = 0.2) -> tuple[str, str]:
  """Splits deduplicated paragraphs into strictly disjoint train/val slices."""
  if not (0.0 < val_fraction < 1.0):
    raise ValueError(f'val_fraction must be in (0, 1), got {val_fraction}')
  seen: set[str] = set()
  paragraphs: list[str] = []
  for raw in text.split('\n\n'):
    para = raw.strip()
    if para and para not in seen:
      seen.add(para)
      paragraphs.append(para)
  if len(paragraphs) < 2:
    raise ValueError('Corpus must contain at least 2 distinct paragraphs')
  n_val = max(1, int(round(len(paragraphs) * val_fraction)))
  n_train = max(1, len(paragraphs) - n_val)
  train_text = '\n\n'.join(paragraphs[:n_train])
  val_text = '\n\n'.join(paragraphs[n_train:])
  return train_text, val_text


def _merge_pair(
    ids: list[int], pair: tuple[int, int], new_id: int
) -> list[int]:
  """Replaces non-overlapping left-to-right occurrences of pair with new_id."""
  out: list[int] = []
  i = 0
  n = len(ids)
  a, b = pair
  while i < n:
    if i + 1 < n and ids[i] == a and ids[i + 1] == b:
      out.append(new_id)
      i += 2
    else:
      out.append(ids[i])
      i += 1
  return out


@dataclass(frozen=True)
class BPETokenizer:
  """Lossless byte-level BPE tokenizer with deterministic tie-breaking."""

  merges: tuple[tuple[tuple[int, int], int], ...]

  @property
  def vocab_size(self) -> int:
    return 256 + len(self.merges)

  def _build_vocab(self) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in self.merges:
      vocab[new_id] = vocab[a] + vocab[b]
    return vocab

  def encode(self, text: str) -> list[int]:
    """Encodes a UTF-8 string into integer token IDs."""
    ids = list(text.encode('utf-8'))
    if len(ids) < 2 or not self.merges:
      return ids
    rank = {pair: idx for idx, (pair, _) in enumerate(self.merges)}
    pair_to_id = {pair: new_id for pair, new_id in self.merges}
    while len(ids) >= 2:
      best_pair: tuple[int, int] | None = None
      best_rank = len(self.merges)
      for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        r = rank.get(pair)
        if r is not None and r < best_rank:
          best_rank = r
          best_pair = pair
      if best_pair is None:
        break
      ids = _merge_pair(ids, best_pair, pair_to_id[best_pair])
    return ids

  def decode(self, ids: Sequence[int]) -> str:
    """Decodes token IDs back to a UTF-8 string."""
    vocab = self._build_vocab()
    raw = b''.join(vocab[int(token_id)] for token_id in ids)
    return raw.decode('utf-8', errors='replace')

  def to_dict(self) -> dict[str, Any]:
    """Serializes the tokenizer to JSON-compatible primitives."""
    return {
        'merges': [[[a, b], new_id] for (a, b), new_id in self.merges],
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> BPETokenizer:
    """Restores a tokenizer from its serialized dictionary."""
    merges = tuple(
        ((int(pair[0]), int(pair[1])), int(new_id))
        for pair, new_id in data['merges']
    )
    return cls(merges=merges)


def train_bpe(text: str, vocab_size: int = 384) -> BPETokenizer:
  """Trains a byte-level BPE tokenizer on text up to vocab_size tokens."""
  if vocab_size < 256:
    raise ValueError(f'vocab_size must be >= 256, got {vocab_size}')
  ids = list(text.encode('utf-8'))
  merges: list[tuple[tuple[int, int], int]] = []
  num_merges = vocab_size - 256
  for step in range(num_merges):
    if len(ids) < 2:
      break
    counts = collections.Counter(zip(ids, ids[1:]))
    if not counts:
      break
    # Deterministic tie-breaking: highest frequency, then lexicographically smallest pair.
    best_pair, best_count = min(
        counts.items(), key=lambda kv: (-kv[1], kv[0])
    )
    if best_count < 2:
      break
    new_id = 256 + step
    ids = _merge_pair(ids, best_pair, new_id)
    merges.append((best_pair, new_id))
  return BPETokenizer(merges=tuple(merges))
