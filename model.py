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

class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where each position may only look backwards."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must divide evenly into heads"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # One linear layer produces queries, keys and values for all heads at once.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Lower-triangular mask: position t can attend to positions 0..t.
        # register_buffer = moves with .to(device) but is not a trainable parameter.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)                         # 3 x (B, T, C)
        # Split C into H heads of size D, and move heads next to batch.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention, by hand.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)    # (B, H, T, T)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v                                                   # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)              # re-join heads
        return self.resid_drop(self.proj(y))
    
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

class TransformerBlock(nn.Module):
    """One transformer block (pre-LayerNorm, residual connections)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # tokens talk to each other
        x = x + self.mlp(self.ln2(x))   # each token thinks on its own
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # what the token is
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # where it is
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # The input embedding and output projection share weights.
        # Fewer parameters, and usually a bit better on small data.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. targets: (B, T) next-token ids, or None."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size"

        pos = torch.arange(T, device=idx.device)                 # (T,)
        x = self.tok_emb(idx) + self.pos_emb(pos)                # (B, T, C)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                 # (B, T, V)

        loss = None
        if targets is not None:
            # cross_entropy wants (N, V) logits and (N,) targets.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        """Autoregressively extend idx (B, T) by up to max_new_tokens tokens."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]      # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature       # only the last position
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx

    @torch.no_grad()
    def sequence_logprob(self, ids):
        """Total log-probability the model assigns to a token sequence (list of ints).

        Used to turn the language model into a classifier: score the same
        headline with "positive" and with "negative" and see which it prefers.
        """
        ids = ids[: self.cfg.block_size + 1]
        x = torch.tensor(ids[:-1], device=self.lm_head.weight.device).unsqueeze(0)
        y = torch.tensor(ids[1:], device=x.device).unsqueeze(0)
        logits, _ = self(x)
        logp = F.log_softmax(logits, dim=-1)
        return logp.gather(-1, y.unsqueeze(-1)).sum().item()
