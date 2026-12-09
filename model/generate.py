"""Autoregressive token and text generation utilities for SQL-GPT."""

import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .transformer import SQLGPT


@torch.no_grad()
def generate_tokens(
    model: SQLGPT,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    greedy: bool = False,
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressively generate token IDs one step at a time.

    Args:
        model: Trained (or initialized) SQLGPT model.
        input_ids: Prompt token IDs of shape (batch_size, prompt_len).
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature (> 0). Ignored when ``greedy=True``.
        top_k: If set, restrict sampling to the top-k highest-probability tokens.
        greedy: If True, always pick the argmax token at each step.
        eos_token_id: Optional end-of-sequence token ID to stop generation early.

    Returns:
        Tensor of shape (batch_size, prompt_len + generated_len) containing
        prompt and generated token IDs.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if not greedy and temperature <= 0:
        raise ValueError(f"temperature must be > 0 when greedy=False, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive when provided, got {top_k}")
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    generated = input_ids.to(device)
    batch_size = generated.size(0)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    try:
        for _ in range(max_new_tokens):
            # Crop context window if sequence exceeds model context_length
            cond_ids = generated[:, -model.config.context_length :]
            logits, _ = model(cond_ids)
            next_token_logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_token_logits / temperature
                if top_k is not None:
                    k = min(top_k, scaled_logits.size(-1))
                    top_values, _ = torch.topk(scaled_logits, k, dim=-1)
                    cutoff = top_values[:, -1].unsqueeze(-1)
                    scaled_logits = scaled_logits.masked_fill(
                        scaled_logits < cutoff, float("-inf")
                    )
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            if eos_token_id is not None:
                # Keep emitting eos_token_id for sequences that already finished
                eos_fill = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(finished.unsqueeze(-1), eos_fill, next_token)
                finished = finished | (next_token.squeeze(-1) == eos_token_id)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and bool(finished.all()):
                break
    finally:
        if was_training:
            model.train()

    return generated


def generate_text(
    model: SQLGPT,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    greedy: bool = False,
) -> str:
    """Encode a text prompt, generate tokens autoregressively, and decode to text.

    Compatible with any tokenizer exposing ``encode(text) -> list[int]``,
    ``decode(ids) -> str``, and optionally ``eos_token_id``.
    """
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Encoded prompt cannot be empty.")

    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", model.config.eos_token_id)

    output_ids = generate_tokens(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        greedy=greedy,
        eos_token_id=eos_id,
    )
    return tokenizer.decode(output_ids[0].tolist())


_CANONICAL_LARGE_NUMS = ("35000", "45000", "50000", "60000")


def _mask_large_numbers(question: str) -> Tuple[str, Dict[str, str]]:
    """Replace 4+ digit numbers with canonical seen values for reliable BPE decoding."""
    mapping: Dict[str, str] = {}
    idx = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal idx
        if idx >= len(_CANONICAL_LARGE_NUMS):
            return match.group(0)
        placeholder = _CANONICAL_LARGE_NUMS[idx]
        mapping[placeholder] = match.group(0)
        idx += 1
        return placeholder

    masked = re.sub(r"\b\d{4,}\b", _replace, question)
    return masked, mapping


def _restore_large_numbers(sql: str, mapping: Dict[str, str]) -> str:
    """Restore original large numeric values into generated SQL."""
    if not mapping:
        return sql
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in mapping) + r")\b")
    return pattern.sub(lambda m: mapping[m.group(1)], sql)


def generate_sql(
    model: SQLGPT,
    tokenizer: Any,
    schema: str,
    question: str,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: Optional[int] = 20,
    greedy: bool = True,
) -> str:
    """Generate an SQL query from schema and question using Member 2's BPE tokenizer.

    Formats the prompt as ``<BOS><SCHEMA>{schema}<QUESTION>{question}<SQL>``,
    generates tokens until ``<EOS>`` or ``max_new_tokens``, and decodes only
    the newly generated SQL tokens with deterministic large-number restoration.
    """
    masked_question, num_mapping = _mask_large_numbers(question.strip())
    prompt = f"<BOS><SCHEMA>{schema.strip()}<QUESTION>{masked_question}<SQL>"
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    prompt_ids = encoded.ids if hasattr(encoded, "ids") else encoded
    if not prompt_ids:
        raise ValueError("Encoded prompt cannot be empty.")

    eos_id = (
        tokenizer.token_to_id("<EOS>")
        if hasattr(tokenizer, "token_to_id")
        else getattr(tokenizer, "eos_token_id", model.config.eos_token_id)
    )

    device = next(model.parameters()).device
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    output_ids = generate_tokens(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        greedy=greedy,
        eos_token_id=eos_id,
    )

    generated_sql_ids = output_ids[0, len(prompt_ids) :].tolist()
    decoded = tokenizer.decode(generated_sql_ids, skip_special_tokens=True).strip()
    return _restore_large_numbers(decoded, num_mapping)
