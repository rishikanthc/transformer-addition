import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange


@dataclass
class TransfomerConfig:
    vocab_size: int
    max_seq_len: int
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        return self.d_model // self.n_heads


class MHSA(nn.Module):
    def __init__(self, config: TransfomerConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.dropout = config.dropout
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.d_model, self.d_model, False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, False)

        self.out_proj = nn.Linear(self.d_model, self.d_model, False)

        self.attn_dropout = nn.Dropout(self.dropout)
        self.out_dropout = nn.Dropout(self.dropout)

        mask = torch.tril(config.max_seq_len, config.max_seq_len).bool()
        self.register_buffer("causal_mask", mask, False)

    def forward(self, x: torch.Tensor):
        b, t, d = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = rearrange(q, "b t (h d) -> b h t d", h=self.n_heads)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.n_heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.n_heads)

        attn_scores = einsum(q, k, "b h t_q d, b h t_k d -> b h t_q t_k")
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        mask = self.causal_mask
        scores = attn_scores.masked_fill(~mask, float("-inf"))  # ty:ignore[unsupported-operator]

        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        out = einsum(attn_probs, v, "b h t_q t_k, b h t_k d -> b h t_q d")
        out = rearrange(out, "b h t d -> b t (h d)")

        out = self.out_proj(out)
        out = self.out_dropout(out)

        return out


class FFN(nn.Module):
    def __init__(self, config: TransfomerConfig):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransfomerConfig):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.attn = MHSA(config)
        self.ffn = FFN(config)

    def forward(self, x: torch.Tensor):
        out = self.ln1(x)
        out = self.attn(out)
        out = x + out

        out = self.ln2(out)
        out = self.ffn(out)
        out = x + out

        return out


class TinyTransformer(nn.Module):
    def __init__(self, config: TransfomerConfig):
        super().__init__()

        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        self.final_ln = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, False)

    def forward(self, x: torch.Tensor):
        b, t = x.shape
        tok = self.token_embed(x)
        pos = torch.arange(t, device=x.device)
        pos = self.pos_embed(pos)
        pos = rearrange(pos, "b t -> 1 b t")

        out = tok + pos

        for block in self.blocks:
            out = block(out)

        out = self.final_ln(out)
        out = self.head(out)

        return out
