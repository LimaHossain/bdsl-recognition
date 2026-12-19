"""The three model families compared in the project.

SVM          sees ONE summary vector per clip (averages over time).  No sense of order.   -> classical baseline
LSTM         reads the clip frame by frame and keeps a memory.                            -> recurrent model
Transformer  every frame can look at every other frame (self-attention).                  -> attention model
"""
import math

import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """Linear squeeze -> (bi)LSTM -> attention pooling -> classifier.
    Attention pooling = the network learns which frames matter and averages them with those weights."""

    def __init__(self, in_dim, n_classes, hidden=128, layers=2, bidirectional=True, dropout=0.3, pool="attn"):
        super().__init__()
        self.pool = pool
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if layers > 1 else 0.0)
        out = hidden * (2 if bidirectional else 1)
        self.attn = nn.Linear(out, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out, n_classes)

    def embed(self, x, return_attn=False):
        h, _ = self.rnn(self.inp(x))                       # (B, T, out)
        w = torch.softmax(self.attn(h).squeeze(-1), 1)     # (B, T) importance of each frame
        if self.pool == "attn":
            z = (h * w.unsqueeze(-1)).sum(1)
        elif self.pool == "mean":
            z = h.mean(1)
        else:                                              # 'last'
            z = h[:, -1]
        return (z, [w]) if return_attn else z

    def forward(self, x):
        return self.fc(self.drop(self.embed(x)))


class Block(nn.Module):
    """One Transformer encoder block, written out so the attention weights can be read."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(D // self.h), -1)   # (B, heads, T, T)
        y = (self.drop(att) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.o(y))
        x = x + self.drop(self.mlp(self.n2(x)))
        return x, att


class TransformerClassifier(nn.Module):
    """Linear projection + position embedding + a [CLS] token + N encoder blocks."""

    def __init__(self, in_dim, n_classes, d_model=128, heads=4, layers=3, ff=256, dropout=0.2, max_len=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.Dropout(dropout))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(d_model, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, n_classes)

    def embed(self, x, return_attn=False):
        z = torch.cat([self.cls.expand(len(x), -1, -1), self.proj(x)], 1)
        z = z + self.pos[:, :z.shape[1]]
        atts = []
        for b in self.blocks:
            z, a = b(z)
            atts.append(a)
        z = self.norm(z)[:, 0]
        return (z, atts) if return_attn else z

    def forward(self, x):
        return self.fc(self.embed(x))


def build_model(name, in_dim, n_classes, **kw):
    if name == "lstm":
        return LSTMClassifier(in_dim, n_classes, **kw)
    if name == "lstm_uni":                                   # plain one-direction LSTM, last state (the simplest LSTM)
        return LSTMClassifier(in_dim, n_classes, bidirectional=False, pool="last", **kw)
    if name == "transformer":
        return TransformerClassifier(in_dim, n_classes, **kw)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
