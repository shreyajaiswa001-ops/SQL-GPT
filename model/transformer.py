"""Decoder-only GPT Transformer architecture for SQL-GPT."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention
from .config import GPTConfig
from .feedforward import FeedForward


class TransformerBlock(nn.Module):
    """Single GPT decoder block with Pre-LayerNorm and residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and feed-forward sublayers with residual paths."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


class SQLGPT(nn.Module):
    """Custom decoder-only GPT language model built from scratch in PyTorch."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # Token and learned positional embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.context_length, config.n_embd)
        self.emb_dropout = nn.Dropout(config.dropout)

        # Stack of decoder Transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )

        # Final layer normalization and language modeling head
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layer) as in GPT-2
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize weights randomly from a zero-mean normal distribution."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run a forward pass and optionally compute next-token cross-entropy loss.

        Args:
            input_ids: Integer token IDs of shape (batch_size, seq_len).
            targets: Optional target token IDs of shape (batch_size, seq_len).
            ignore_index: Target ID to ignore in loss calculation (e.g. padding).

        Returns:
            Tuple of (logits, loss), where logits has shape
            (batch_size, seq_len, vocab_size) and loss is a scalar tensor or None.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")

        batch_size, seq_len = input_ids.size()
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds context_length ({self.config.context_length})"
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        x = self.emb_dropout(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return logits, loss

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return the exact number of model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return a breakdown of unique trainable parameters by component."""
        seen = set()
        breakdown: Dict[str, int] = {
            "token_embedding": 0,
            "position_embedding": 0,
            "transformer_blocks": 0,
            "final_layernorm": 0,
            "lm_head": 0,
        }
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if name.startswith("token_embedding"):
                breakdown["token_embedding"] += param.numel()
            elif name.startswith("position_embedding"):
                breakdown["position_embedding"] += param.numel()
            elif name.startswith("blocks"):
                breakdown["transformer_blocks"] += param.numel()
            elif name.startswith("ln_f"):
                breakdown["final_layernorm"] += param.numel()
            elif name.startswith("lm_head"):
                breakdown["lm_head"] += param.numel()
        breakdown["total_trainable"] = sum(breakdown.values())
        return breakdown
