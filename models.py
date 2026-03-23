import math
from dataclasses import dataclass
from typing import List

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
    n_layers: int = 1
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

        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len)).bool()
        self.register_buffer("causal_mask", mask, False)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        head_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = rearrange(q, "b t (h d) -> b h t d", h=self.n_heads)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.n_heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.n_heads)

        attn_scores = einsum(q, k, "b h t_q d, b h t_k d -> b h t_q t_k")
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        mask = self.causal_mask[:t, :t]
        scores = attn_scores.masked_fill(~mask, float("-inf"))  # ty:ignore[unsupported-operator]

        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        out = einsum(attn_probs, v, "b h t_q t_k, b h t_k d -> b h t_q d")
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        out = rearrange(out, "b h t d -> b t (h d)")

        out = self.out_proj(out)
        out = self.out_dropout(out)

        if return_attention:
            return out, attn_probs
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

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        head_mask: torch.Tensor | None = None,
        disable_ffn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn_out = self.attn(
            self.ln1(x),
            return_attention=return_attention,
            head_mask=head_mask,
        )
        if return_attention:
            attn_values, attn_map = attn_out
        else:
            attn_values = attn_out
            attn_map = None

        out = x + attn_values
        if not disable_ffn:
            out = out + self.ffn(self.ln2(out))
        if return_attention:
            assert attn_map is not None
            return out, attn_map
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

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        head_mask_by_layer: list[torch.Tensor | None] | None = None,
        disable_ffn_by_layer: list[bool] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, List[torch.Tensor]]:
        b, t = x.shape
        tok = self.token_embed(x)
        pos = torch.arange(t, device=x.device)
        pos = self.pos_embed(pos)
        pos = rearrange(pos, "t d -> 1 t d")

        out = tok + pos
        out = self.dropout(out)

        attention_maps: List[torch.Tensor] = []
        if head_mask_by_layer is None:
            head_mask_by_layer = [None] * len(self.blocks)
        if disable_ffn_by_layer is None:
            disable_ffn_by_layer = [False] * len(self.blocks)

        for block, head_mask, disable_ffn in zip(
            self.blocks,
            head_mask_by_layer,
            disable_ffn_by_layer,
            strict=True,
        ):
            block_out = block(
                out,
                return_attention=return_attention,
                head_mask=head_mask,
                disable_ffn=disable_ffn,
            )
            if return_attention:
                out, attn_map = block_out
                attention_maps.append(attn_map)
            else:
                out = block_out

        out = self.final_ln(out)
        out = self.head(out)

        if return_attention:
            return out, attention_maps
        return out
