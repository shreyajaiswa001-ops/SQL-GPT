import json
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


def format_prompt(schema, question):
    return f"<BOS><SCHEMA>{schema}<QUESTION>{question}<SQL>"


class SQLDataset(Dataset):
    def __init__(self, data_path, tokenizer_path, context_length=256):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.context_length = context_length
        self.pad = self.tokenizer.token_to_id("<PAD>")
        self.sql = self.tokenizer.token_to_id("<SQL>")
        self.samples = []
        self.skipped = 0
        with open(data_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = format_prompt(r["schema"], r["question"]) + r["sql"] + "<EOS>"
                ids = self.tokenizer.encode(text, add_special_tokens=False).ids
                if len(ids) > context_length + 1:
                    self.skipped += 1
                    continue
                self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ids = self.samples[index]
        boundary = ids.index(self.sql)
        x = ids[:-1]
        y = ids[1:]
        # y[i] is ids[i+1]; start scoring the token after <SQL>.
        y = [-100 if i < boundary else token for i, token in enumerate(y)]
        padding = self.context_length - len(x)
        return {"input_ids": torch.tensor(x + [self.pad]*padding, dtype=torch.long),
                "labels": torch.tensor(y + [-100]*padding, dtype=torch.long),
                "attention_mask": torch.tensor([1]*len(x) + [0]*padding, dtype=torch.long)}


def make_loader(data_path, tokenizer_path, batch_size=32, context_length=256, shuffle=False):
    ds = SQLDataset(data_path, tokenizer_path, context_length)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
