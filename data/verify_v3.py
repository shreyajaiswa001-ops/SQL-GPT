import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from dataset import make_loader

base = Path(__file__).resolve().parent
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
assert tok.get_vocab_size() == 714
for name in ["train_v3.jsonl", "validation.jsonl", "test.jsonl"]:
    loader = make_loader(base / name, base / "tokenizer.json", batch_size=32,
                         context_length=256, shuffle=False)
    assert loader.dataset.skipped == 0
    n = 0
    for batch in loader:
        x, y, mask = (batch[k] for k in ("input_ids", "labels", "attention_mask"))
        assert x.shape == y.shape == mask.shape and x.shape[1] == 256
        assert x.dtype == y.dtype == torch.long
        assert ((x >= 0) & (x < tok.get_vocab_size())).all()
        assert ((mask == 0) | (mask == 1)).all()
        assert (y[mask == 0] == -100).all()
        for row, labels, m in zip(x, y, mask):
            i = (row == tok.token_to_id("<SQL>")).nonzero().flatten()
            assert len(i) == 1
            boundary = int(i[0])
            last = int(m.sum()) - 1
            assert (labels[:boundary] == -100).all()
            assert (labels[boundary:last] == row[boundary+1:last+1]).all()
            assert int(labels[last]) == tok.token_to_id("<EOS>")
        targets = y[y != -100]
        assert targets.numel() and ((targets >= 0) & (targets < tok.get_vocab_size())).all()
        n += len(x)
    assert n == len(loader.dataset)
    print(f"{name}: PASSED | {n} records | {len(loader)} batches | 0 skipped")
print("Vocabulary:", tok.get_vocab_size(), "Context length: 256")
