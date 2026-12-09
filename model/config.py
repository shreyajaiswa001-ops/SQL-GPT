"""Configuration dataclasses for the SQL-GPT Transformer model and training pipeline."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class GPTConfig:
    """Hyperparameters for the decoder-only SQL-GPT Transformer.

    Default values match Member 2's BPE tokenizer & dataset while targeting
    approximately 4.3M trainable parameters:
    - 4 Transformer layers
    - 4 attention heads
    - 288 embedding dimension (1152 FFN inner dimension)
    - 256 context length
    - 714 vocabulary size (with tied input/output embeddings)
    """

    vocab_size: int = 714
    context_length: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 288
    d_ff: Optional[int] = None
    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {self.n_embd}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.d_ff is None:
            self.d_ff = 4 * self.n_embd
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GPTConfig":
        """Reconstruct a GPTConfig instance from a dictionary."""
        return cls(**data)


@dataclass
class TrainingConfig:
    """Hyperparameters for training SQL-GPT."""

    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    epochs: int = 20
    grad_clip: float = 1.0
    use_amp: bool = True
    eval_interval: int = 1
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be non-negative, got {self.grad_clip}")
        if self.eval_interval <= 0:
            raise ValueError(f"eval_interval must be positive, got {self.eval_interval}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Reconstruct a TrainingConfig instance from a dictionary."""
        data = dict(data)
        if "betas" in data and isinstance(data["betas"], list):
            data["betas"] = tuple(data["betas"])
        return cls(**data)
