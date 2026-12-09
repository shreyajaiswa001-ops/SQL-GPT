"""Position-wise feed-forward network module for SQL-GPT."""

import torch
import torch.nn as nn

from .config import GPTConfig


class FeedForward(nn.Module):
    """Two-layer position-wise feed-forward network with GELU activation.

    Expands embeddings from ``n_embd`` to ``d_ff`` (typically ``4 * n_embd``),
    applies a non-linear GELU activation, projects back to ``n_embd``, and
    applies dropout for regularization.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        d_ff = config.d_ff if config.d_ff is not None else 4 * config.n_embd
        self.fc_in = nn.Linear(config.n_embd, d_ff, bias=config.bias)
        self.activation = nn.GELU()
        self.fc_out = nn.Linear(d_ff, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply position-wise feed-forward transformation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_embd).

        Returns:
            Output tensor of shape (batch_size, seq_len, n_embd).
        """
        x = self.fc_in(x)
        x = self.activation(x)
        x = self.fc_out(x)
        return self.dropout(x)
