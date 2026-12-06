"""
A tiny GPT language model written with PyTorch.

B = batch size
T = sequence length (time)
C = embedding size (n_embd)
H = number of heads
D = head size (C // H), V = vocab size
"""

import math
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
