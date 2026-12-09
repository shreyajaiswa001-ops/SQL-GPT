"""PyTorch training pipeline, hardware optimization, and loss visualization for SQL-GPT."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

from .checkpoint import load_checkpoint, save_checkpoint
from .config import TrainingConfig
from .transformer import SQLGPT


def get_device() -> torch.device:
    """Detect the best available compute device (NVIDIA CUDA GPU or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class NextTokenDataset(Dataset):
    """Dataset of token ID sequences formatted for next-token prediction.

    Each sequence is truncated to at most ``context_length + 1`` tokens so that
    ``x = seq[:-1]`` and ``y = seq[1:]`` fit within ``context_length``.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        context_length: int,
    ) -> None:
        if not sequences:
            raise ValueError("sequences cannot be empty")
        self.sequences: List[List[int]] = []
        for idx, seq in enumerate(sequences):
            trimmed = list(seq)[: context_length + 1]
            if len(trimmed) < 2:
                raise ValueError(f"Sequence at index {idx} must have at least 2 tokens")
            self.sequences.append(trimmed)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> List[int]:
        return self.sequences[idx]


def _collate_next_token_batch(
    batch: List[List[int]],
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically pad a mini-batch to its longest sequence to avoid wasted compute."""
    max_len = max(len(seq) for seq in batch)
    batch_size = len(batch)

    x = torch.full((batch_size, max_len - 1), pad_token_id, dtype=torch.long)
    y = torch.full((batch_size, max_len - 1), ignore_index, dtype=torch.long)

    for i, seq in enumerate(batch):
        seq_len = len(seq)
        t = torch.tensor(seq, dtype=torch.long)
        x[i, : seq_len - 1] = t[:-1]
        y[i, : seq_len - 1] = t[1:]

    return x, y


def create_dataloader(
    sequences: Sequence[Sequence[int]],
    batch_size: int,
    context_length: int,
    pad_token_id: int = 0,
    shuffle: bool = True,
) -> DataLoader:
    """Create a mini-batch PyTorch DataLoader for next-token prediction."""
    dataset = NextTokenDataset(
        sequences=sequences,
        context_length=context_length,
    )
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: _collate_next_token_batch(
            batch, pad_token_id=pad_token_id
        ),
    )


class Trainer:
    """End-to-end trainer for SQLGPT with AdamW, AMP, gradient clipping, and checkpointing."""

    def __init__(
        self,
        model: SQLGPT,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.device = device if device is not None else get_device()
        self.model = model.to(self.device)

        self.amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        self.optimizer = self._configure_optimizer()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.current_epoch = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.best_val_loss = float("inf")

    def _configure_optimizer(self) -> torch.optim.AdamW:
        """Create AdamW optimizer with decoupled weight decay on 2D+ weights only."""
        decay_params = []
        no_decay_params = []
        seen = set()

        for _, param in self.model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=self.config.betas,
        )

    @staticmethod
    def _unpack_batch(batch: object) -> Tuple[torch.Tensor, torch.Tensor]:
        """Support both dict batches (Member 2 SQLDataset) and (x, y) tuples.

        When ``attention_mask`` is present, trims trailing padding columns to the
        longest active sequence in the batch for faster training without changing
        causal outputs or loss.
        """
        if isinstance(batch, dict):
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            if "attention_mask" in batch:
                max_len = int(batch["attention_mask"].sum(dim=1).max().item())
                if max_len > 0:
                    input_ids = input_ids[:, :max_len]
                    labels = labels[:, :max_len]
            return input_ids, labels
        return batch[0], batch[1]  # type: ignore[index]

    def train_epoch(self, train_loader: DataLoader) -> float:
        """Run one training epoch over mini-batches and return mean training loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids, targets = self._unpack_batch(batch)
            input_ids = input_ids.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                _, loss = self.model(input_ids, targets=targets)

            if loss is None:
                raise RuntimeError("Model forward pass returned None loss during training")

            self.scaler.scale(loss).backward()

            if self.config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item())
            num_batches += 1

        if num_batches == 0:
            raise ValueError("train_loader produced zero batches")
        return total_loss / num_batches

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> float:
        """Compute mean validation loss over ``val_loader``."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in val_loader:
            input_ids, targets = self._unpack_batch(batch)
            input_ids = input_ids.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                _, loss = self.model(input_ids, targets=targets)

            if loss is None:
                raise RuntimeError("Model forward pass returned None loss during validation")

            total_loss += float(loss.item())
            num_batches += 1

        if num_batches == 0:
            raise ValueError("val_loader produced zero batches")
        return total_loss / num_batches

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        resume_from: Optional[Union[str, Path]] = None,
        verbose: bool = True,
        best_filename: str = "best_model.pt",
        latest_filename: Optional[str] = "latest_checkpoint.pt",
    ) -> Dict[str, List[float]]:
        """Train the model for ``config.epochs`` with optional validation and resumption."""
        start_epoch = 0
        if resume_from is not None:
            state = load_checkpoint(
                filepath=resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scaler=self.scaler,
                map_location=self.device,
            )
            start_epoch = state["epoch"]
            self.train_losses = list(state["train_losses"])
            self.val_losses = list(state["val_losses"])
            self.best_val_loss = state["best_val_loss"]
            if verbose:
                print(f"Resumed training from {resume_from} at epoch {start_epoch}")

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(start_epoch + 1, self.config.epochs + 1):
            self.current_epoch = epoch
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)

            val_loss: Optional[float] = None
            if val_loader is not None and (epoch % self.config.eval_interval == 0):
                val_loss = self.evaluate(val_loader)
                self.val_losses.append(val_loss)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    save_checkpoint(
                        ckpt_dir / best_filename,
                        model=self.model,
                        optimizer=self.optimizer,
                        scaler=self.scaler,
                        epoch=epoch,
                        train_losses=self.train_losses,
                        val_losses=self.val_losses,
                        best_val_loss=self.best_val_loss,
                        training_config=self.config,
                    )

            if latest_filename is not None:
                save_checkpoint(
                    ckpt_dir / latest_filename,
                    model=self.model,
                    optimizer=self.optimizer,
                    scaler=self.scaler,
                    epoch=epoch,
                    train_losses=self.train_losses,
                    val_losses=self.val_losses,
                    best_val_loss=self.best_val_loss,
                    training_config=self.config,
                )

            if verbose:
                msg = f"Epoch {epoch:03d}/{self.config.epochs:03d} | Train Loss: {train_loss:.4f}"
                if val_loss is not None:
                    msg += f" | Val Loss: {val_loss:.4f}"
                print(msg)

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }

    def plot_losses(
        self,
        results_dir: Optional[Union[str, Path]] = None,
        train_filename: str = "training_loss.png",
        val_filename: str = "validation_loss.png",
        combined_filename: Optional[str] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """Plot and save Training Loss vs Epochs and Validation Loss vs Epochs."""
        out_dir = Path(results_dir) if results_dir is not None else Path(self.config.results_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        epochs = list(range(1, len(self.train_losses) + 1))

        if combined_filename is not None:
            combined_path = out_dir / combined_filename
            plt.figure(figsize=(8, 5))
            plt.plot(epochs, self.train_losses, marker="o", linewidth=2, label="Training Loss")
            if self.val_losses:
                val_epochs = [
                    (i + 1) * self.config.eval_interval for i in range(len(self.val_losses))
                ]
                plt.plot(
                    val_epochs,
                    self.val_losses,
                    marker="s",
                    color="tab:orange",
                    linewidth=2,
                    label="Validation Loss",
                )
            plt.title("Training & Validation Loss vs Epochs")
            plt.xlabel("Epoch")
            plt.ylabel("Cross-Entropy Loss")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.legend()
            plt.tight_layout()
            plt.savefig(combined_path, dpi=150)
            plt.close()
            return combined_path, None

        train_plot_path = out_dir / train_filename

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, self.train_losses, marker="o", linewidth=2, label="Training Loss")
        plt.title("Training Loss vs Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(train_plot_path, dpi=150)
        plt.close()

        val_plot_path: Optional[Path] = None
        if self.val_losses:
            val_plot_path = out_dir / val_filename
            val_epochs = [
                (i + 1) * self.config.eval_interval for i in range(len(self.val_losses))
            ]

            plt.figure(figsize=(8, 5))
            plt.plot(
                val_epochs,
                self.val_losses,
                marker="s",
                color="tab:orange",
                linewidth=2,
                label="Validation Loss",
            )
            plt.title("Validation Loss vs Epochs")
            plt.xlabel("Epoch")
            plt.ylabel("Cross-Entropy Loss")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.legend()
            plt.tight_layout()
            plt.savefig(val_plot_path, dpi=150)
            plt.close()

        return train_plot_path, val_plot_path
