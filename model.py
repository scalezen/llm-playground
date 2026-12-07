"""
A tiny GPT language model written with PyTorch.

B = batch size
T = sequence length (time)
C = embedding size (n_embd)
H = number of heads
D = head size (C // H), V = vocab size
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# Tokenizer
class CharTokenizer:
    """Character-level tokenizer: every distinct character is one token.

    Character-level is the right call for a tiny corpus: a word or BPE
    vocabulary would be mostly words the model sees once or never.
    """

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(text)

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        # Characters never seen in training are dropped rather than crashing.
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


class WordTokenizer:
    """Word-level tokenizer: every word or punctuation mark is one token.

    "AAPL|positive|Apple beats estimates\\n"
        -> ["aapl", "|", "positive", "|", "apple", "beats", "estimates", "\\n"]

    Words seen fewer than min_count times become <unk>, which keeps the
    vocabulary (and so the embedding table) small. Text is lowercased, and
    spaces are not stored: decode() puts one space between tokens.
    """

    UNK = "<unk>"
    # newline, a run of letters/digits, or any other single character (| $ % ...).
    PATTERN = re.compile(r"\n|\w+|[^\w\s]")

    def __init__(self, words):
        self.words = list(words)
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.itos = {i: w for i, w in enumerate(self.words)}

    @classmethod
    def split(cls, text):
        return cls.PATTERN.findall(text.lower())

    @classmethod
    def from_text(cls, text, min_count=3):
        counts = Counter(cls.split(text))
        # <unk>, newline and the | separator are always in the vocabulary.
        specials = [cls.UNK, "\n", "|"]
        common = sorted(
            w for w, c in counts.items() if c >= min_count and w not in specials
        )
        return cls(specials + common)

    @property
    def vocab_size(self):
        return len(self.words)

    def encode(self, s):
        unk = self.stoi[self.UNK]
        return [self.stoi.get(w, unk) for w in self.split(s)]

    def decode(self, ids):
        text = " ".join(self.itos[int(i)] for i in ids)
        # no spaces around | or newline, so "aapl|positive|" decodes back exactly.
        return re.sub(r" ?([|\n]) ?", r"\1", text)


# Model
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128  # max context length in tokens
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, nonlinearity, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)
