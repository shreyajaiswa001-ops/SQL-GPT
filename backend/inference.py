
import torch
from pathlib import Path
from tokenizers import Tokenizer

from model.checkpoint import load_checkpoint
from model.generate import generate_sql as model_generate_sql


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "sql_gpt_v3.pth"
TOKENIZER_PATH = BASE_DIR / "data" / "tokenizer.json"
SCHEMA_PATH = BASE_DIR / "data" / "schema.sql"

# Select device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Model and tokenizer will load only once
model = None
tokenizer = None
schema = None


def load_model():
    """Load the trained GPT model and custom BPE tokenizer."""

    global model, tokenizer, schema

    if model is not None:
        return

    print(f"Loading SQL-GPT on {DEVICE}...")

    # Load trained checkpoint and reconstruct architecture
    checkpoint = load_checkpoint(
        filepath=CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = checkpoint["model"]
    model.to(DEVICE)
    model.eval()

    # Load the exact tokenizer used during training
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    # Load database schema
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    print("SQL-GPT model loaded successfully!")
    print("Parameters:", model.count_parameters())


def generate_sql(question: str):
    """Generate SQL from a natural language question."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    load_model()

    query = model_generate_sql(
        model=model,
        tokenizer=tokenizer,
        schema=schema,
        question=question.strip(),
        max_new_tokens=96,
        greedy=True
    )

    return query


if __name__ == "__main__":

    test_question = "Show the five highest paid employees"

    print("\nQuestion:", test_question)

    generated_query = generate_sql(test_question)

    print("\nGenerated SQL:")
    print(generated_query)
