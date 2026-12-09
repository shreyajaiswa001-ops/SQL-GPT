"""TEMPORARY TESTING TOKENIZER & SYNTHETIC EXAMPLES.

NOTICE:
This module is strictly for Member 1's initial model verification and smoke
testing. It will be replaced during future integration by Member 2's custom
BPE tokenizer and prepared NL-to-SQL dataset.
"""

import re
from typing import Dict, Iterable, List, Sequence


class TemporaryWordTokenizer:
    """Simple temporary word/symbol tokenizer for initial model testing only."""

    SPECIAL_TOKENS = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
    }

    def __init__(self, vocab_size: int = 4096) -> None:
        if vocab_size < len(self.SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(self.SPECIAL_TOKENS)}, got {vocab_size}"
            )
        self.vocab_size = vocab_size
        self.pad_token_id = self.SPECIAL_TOKENS["<pad>"]
        self.bos_token_id = self.SPECIAL_TOKENS["<bos>"]
        self.eos_token_id = self.SPECIAL_TOKENS["<eos>"]
        self.unk_token_id = self.SPECIAL_TOKENS["<unk>"]

        self.token_to_id: Dict[str, int] = dict(self.SPECIAL_TOKENS)
        self.id_to_token: Dict[int, str] = {
            idx: tok for tok, idx in self.SPECIAL_TOKENS.items()
        }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Split text into words, numbers, SQL operators, and punctuation."""
        return re.findall(r"\w+|[^\w\s]", text)

    def fit(self, texts: Iterable[str]) -> "TemporaryWordTokenizer":
        """Build a temporary vocabulary from sample texts up to ``vocab_size``."""
        for text in texts:
            for token in self._tokenize(text):
                if token not in self.token_to_id:
                    if len(self.token_to_id) >= self.vocab_size:
                        return self
                    idx = len(self.token_to_id)
                    self.token_to_id[token] = idx
                    self.id_to_token[idx] = token
        return self

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Convert text into a list of integer token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        for token in self._tokenize(text):
            ids.append(self.token_to_id.get(token, self.unk_token_id))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert a sequence of token IDs back into readable text."""
        special_ids = set(self.SPECIAL_TOKENS.values())
        tokens: List[str] = []
        for idx in token_ids:
            if skip_special_tokens and idx in special_ids:
                continue
            tokens.append(self.id_to_token.get(int(idx), "<unk>"))

        text = " ".join(tokens)
        # Clean up spacing around common punctuation for readability
        text = re.sub(r"\s+([,;.)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)
        return text


def get_temporary_sql_examples() -> List[str]:
    """Return small synthetic NL-to-SQL training strings for smoke testing only."""
    return [
        "Schema: employees (id, name, department, salary) | Question: Show me the five highest-paid employees. | SQL: SELECT * FROM employees ORDER BY salary DESC LIMIT 5;",
        "Schema: employees (id, name, department, salary) | Question: List all employees in engineering. | SQL: SELECT * FROM employees WHERE department = 'engineering';",
        "Schema: employees (id, name, department, salary) | Question: Count total employees. | SQL: SELECT COUNT(*) FROM employees;",
        "Schema: employees (id, name, department, salary) | Question: Find average salary by department. | SQL: SELECT department, AVG(salary) FROM employees GROUP BY department;",
        "Schema: products (id, name, category, price) | Question: Show the cheapest product. | SQL: SELECT * FROM products ORDER BY price ASC LIMIT 1;",
        "Schema: products (id, name, category, price) | Question: List products over 100 dollars. | SQL: SELECT * FROM products WHERE price > 100;",
        "Schema: products (id, name, category, price) | Question: Count products per category. | SQL: SELECT category, COUNT(*) FROM products GROUP BY category;",
        "Schema: orders (id, customer_id, total, status) | Question: Show all completed orders. | SQL: SELECT * FROM orders WHERE status = 'completed';",
        "Schema: orders (id, customer_id, total, status) | Question: Find top 3 largest orders. | SQL: SELECT * FROM orders ORDER BY total DESC LIMIT 3;",
        "Schema: orders (id, customer_id, total, status) | Question: Calculate total revenue from orders. | SQL: SELECT SUM(total) FROM orders;",
        "Schema: students (id, name, grade, age) | Question: List students older than 20. | SQL: SELECT * FROM students WHERE age > 20;",
        "Schema: students (id, name, grade, age) | Question: Show the highest grade. | SQL: SELECT MAX(grade) FROM students;",
    ]
