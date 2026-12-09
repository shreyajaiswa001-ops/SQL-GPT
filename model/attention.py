"""Multi-head causal self-attention module for SQL-GPT."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention layer.

    Projects input embeddings into Queries, Keys, and Values across multiple
    attention heads, applies scaled dot-product attention with a lower-triangular
    causal mask so tokens can only attend to earlier or current positions, and
    projects the concatenated head outputs back to ``n_embd``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.context_length = config.context_length

        # Fused linear projection for Query, Key, and Value tensors
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection combining all attention heads
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular causal mask prevents attending to future tokens
        mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.context_length, config.context_length),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal multi-head self-attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd).

        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd).
        """
        batch_size, seq_len, embed_dim = x.size()
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds model context_length ({self.context_length})"
            )

        # Project and split into Q, K, V each of shape (B, T, n_embd)
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Reshape into (B, n_head, T, head_dim) for parallel head attention
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_head, T, T)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Mask future positions with -inf before softmax
        causal_slice = self.causal_mask[:, :, :seq_len, :seq_len]
        attn_scores = attn_scores.masked_fill(causal_slice == 0, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values: (B, n_head, T, head_dim)
        attn_out = torch.matmul(attn_weights, v)

        # Reassemble heads back to (B, T, n_embd)
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, embed_dim)
        )

        return self.resid_dropout(self.out_proj(attn_out))
