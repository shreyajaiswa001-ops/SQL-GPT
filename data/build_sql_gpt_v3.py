"""Build SQL-GPT V3 from the original V2 ZIP. Python 3, no external dependencies.
Usage: python build_sql_gpt_v3.py V2.zip V3.zip
The output includes a separate verify_v3.py for actual tokenizer/DataLoader checks.
"""
import collections
import hashlib
import io
import itertools
import json
import random
import re
import sqlite3
import sys
import zipfile
from pathlib import Path

VERIFY = '''import sys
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
'''


def build(source, output):
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        original = {name: z.read(name) for name in z.namelist()}
    def records(name):
        return [json.loads(line) for line in original[name].splitlines() if line.strip()]
    train, val, test = [records(n) for n in ('train_v2.jsonl','validation.jsonl','test.jsonl')]
    schema = train[0]['schema']
    assert len({r['schema'] for r in train+val+test}) == 1
    assert len(json.loads(original['tokenizer.json'])['model']['vocab']) == 714
    def qkey(r):
        return (r['schema'], ' '.join(r['question'].casefold().split()).rstrip('?.!'))
    def skey(r):
        return (r['schema'], ' '.join(r['sql'].strip().rstrip(';').split()))
    hold_q = {qkey(r) for r in val+test}
    hold_s = {skey(r) for r in val+test}
    seen = {qkey(r) for r in train}
    # Preserve every V2 record. Reject any new question or exact SQL in legacy held-out sets.
    added, categories = [], collections.Counter()
    rejected = collections.Counter()
    conn = sqlite3.connect(':memory:')
    conn.executescript(original['schema.sql'].decode())
    depts = ['IT','HR','Finance','Sales','Marketing','Operations']
    cities = ['Pune','Mumbai','Delhi','Bengaluru','Chennai','Hyderabad']
    # Populated fictional database for execution checks, including salary ties and endpoints.
    conn.executemany('INSERT INTO employees VALUES (?,?,?,?,?,?)',
        [(i+1, f'Employee {i+1}', depts[i%6], s, i%15, cities[i%6])
         for i,s in enumerate([25000,31000,35000,42000,45000,47000,50000,55000,60000,62000,70000,85000,95000,110000,45000,35000]*3)])
    conn.execute('PRAGMA query_only=ON')
    def add(category, question, sql):
        r = dict(schema=schema, question=question, sql=sql)
        if qkey(r) in hold_q or skey(r) in hold_s:
            rejected['legacy_heldout_overlap'] += 1
            return
        if qkey(r) in seen:
            rejected['duplicate_question'] += 1
            return
        assert sql.startswith('SELECT ')
        conn.execute(sql).fetchall()
        seen.add(qkey(r)); added.append(r); categories[category] += 1
    # All employees, not just a single extreme or the top K.
    for dept in [None]+depts:
        entity = 'all employees' if dept is None else f'all employees in {dept}'
        where = '' if dept is None else f" WHERE department = '{dept}'"
        for direction, order, phrase, pay in [('ASC','ascending','lowest to highest','lowest salary first'),('DESC','descending','highest to lowest','highest salary first')]:
            sql = f'SELECT * FROM employees{where} ORDER BY salary {direction}, id ASC;'
            for q in [f'Sort {entity} by salary in {order} order',f'Arrange {entity} by salary from {phrase}',f'List {entity} with {pay}',f'Show {entity} ordered by salary {order}',f'Display {entity} sorted by pay from {phrase}',f'Return {entity} in {order} salary order',f'Order {entity} by salary {order} without limiting the results',f'Show {entity} by salary, {pay}']:
                add('sorting_without_limit',q,sql)
    # Synonyms deliberately contrasted with ranking. Only return the salary amount.
    for dept in [None]+depts:
        suffix = '' if dept is None else f' in {dept}'
        where = '' if dept is None else f" WHERE department = '{dept}'"
        for func, extreme, size in [('MAX','maximum','largest'),('MIN','minimum','smallest')]:
            sql = f'SELECT {func}(salary) FROM employees{where};'
            for q in [f'What is the {extreme} salary{suffix}?',f'Find the {extreme} employee salary{suffix}',f'Return the {extreme} salary amount{suffix}',f'Calculate the {extreme} salary{suffix}',f'What is the {size} salary amount{suffix}?',f'Show only the {extreme} pay value{suffix}',f'Give the {extreme} salary figure{suffix}',f'How much is the {size} salary{suffix}?']:
                add('max_min_synonyms',q,sql)
    # Grid supplies shared lower and upper bounds; random ranges add variation.
    grid = [(a,b) for a in range(25000,85001,5000) for b in range(40000,115001,10000) if a<b]
    rng = random.Random(43)
    pairs = set(grid)
    while len(pairs)<160:
        a = rng.randrange(25000,90001,250)
        b = rng.randrange(a+1000,125001,250)
        pairs.add((a,b))
    for a,b in sorted(pairs):
        sql = f'SELECT * FROM employees WHERE salary BETWEEN {a} AND {b};'
        for q in [f'Show employees earning between {a} and {b}',f'List employees whose salary is between {a} and {b} inclusive',f'Find employee records with salaries from {a} to {b} inclusive']:
            add('salary_between',q,sql)
    out = train + added
    random.Random(42).shuffle(out)
    assert not ({qkey(r) for r in added}&hold_q)
    assert not ({skey(r) for r in added}&hold_s)
    assert len({qkey(r) for r in added}) == len(added)
    for r in out+val+test: conn.execute(r['sql']).fetchall()
    # These are development smoke tests, not an independent accuracy benchmark.
    checks = [
        ('Sort every employee by salary, descending', 'SELECT * FROM employees ORDER BY salary DESC, id ASC;'),
        ('Arrange the full employee list from lowest pay to highest pay', 'SELECT * FROM employees ORDER BY salary ASC, id ASC;'),
        ('Sort everyone in Operations by pay, highest first', "SELECT * FROM employees WHERE department = 'Operations' ORDER BY salary DESC, id ASC;"),
        ('What is the maximum salary amount across the company?', 'SELECT MAX(salary) FROM employees;'),
        ('What is the minimum salary amount across the company?', 'SELECT MIN(salary) FROM employees;'),
        ('Who are the top 5 employees by salary? Return names and salaries.', 'SELECT name, salary FROM employees ORDER BY salary DESC, id ASC LIMIT 5;'),
        ('Show employees earning between 35000 and 45000', 'SELECT * FROM employees WHERE salary BETWEEN 35000 AND 45000;'),
    ]
    occupied_s = {skey(r) for r in out+val+test}
    for a,b in [(31575,48225),(31575,68375),(42725,68375),(51250,77500),(28900,59600)]:
        q=f'Retrieve employees with pay from {a} through {b}, including both bounds'
        s=f'SELECT * FROM employees WHERE salary BETWEEN {a} AND {b};'
        assert skey(dict(schema=schema,sql=s)) not in occupied_s
        checks.append((q,s))
    dev=[dict(schema=schema,question=q,sql=s) for q,s in checks]
    for r in dev: conn.execute(r['sql']).fetchall()
    conn.close()
    def jsonl(rows): return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    stats = dict(training_file='train_v3.jsonl', training_samples=len(out), v2_training_samples=len(train), new_accepted=len(added), accepted_by_category=dict(categories), rejected=dict(rejected), validation_samples=len(val), test_samples=len(test), vocab_size=714, context_length=256, batch_size=32, batches=(len(out)+31)//32, loss_ignore_index=-100, labels_already_shifted=True, new_exact_heldout_question_overlap=0, new_exact_heldout_sql_overlap=0, original_train_exact_question_overlap=len({qkey(r) for r in train}&hold_q), original_train_exact_sql_overlap=len({skey(r) for r in train}&hold_s), sql_execution_check='passed on populated synthetic SQLite database', dataloader_verified=False, limitations='New exact overlaps excluded; templates and semantic equivalents may still overlap. SQL execution is not a semantic accuracy test. Run verify_v3.py in Colab. Dev regression examples are not independent final test cases.')
    readme = f'''# SQL-GPT V3 — training data handoff
V3 extends all {len(train)} V2 training records with {len(added)} targeted examples (total {len(out)}). The original tokenizer, Dataset/DataLoader, database schema, validation and test files are unchanged. V2 training data is included for comparison.

## Before training
Extract this ZIP, install `tokenizers` and `torch` if needed, run `python verify_v3.py` from the extracted folder. This check was not executed in the generation environment. Use train_v3.jsonl with make_loader and the existing architecture (vocab 714, context 256, batch 32; labels already shifted; ignore index -100).

## Suggested experiment
Load the best V2 weights with a fresh optimizer, start at learning rate 1e-4 for 5–10 additional epochs, keep the best checkpoint separately. Choose the model using validation and development checks; retain V2 as fallback. Evaluate V2 and V3 using identical inference settings, populated database and the same evaluation questions. Report exact match, SQL validity, execution accuracy and per-family results. The old test set is a legacy regression benchmark because failures have already been inspected. dev_regression.jsonl includes reported errors and new wording/ranges; it is not an independent final benchmark. Ask QA for a fresh blind test. Compare ordered rows for sorting; check both BETWEEN bounds and boundary rows. Do not claim accuracy before testing.

## Reproducibility
build_sql_gpt_v3.py takes the original V2 ZIP and an output ZIP path. The generator keeps all V2 records and rejects new exact question/SQL overlaps with legacy validation/test. Semantic overlap is still possible. New SQL executed successfully on a populated fictional database. No model was trained here. Numeric copying may still fail; if so, consider explicit value placeholders and deterministic, parameterized value restoration as a separate model/data/inference revision.
'''
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['train_v2.jsonl','validation.jsonl','test.jsonl','tokenizer.json','dataset.py','schema.sql','v2_stats.json','README_V2.md']:
            z.writestr(name,original[name])
        z.writestr('train_v3.jsonl',jsonl(out));z.writestr('dev_regression.jsonl',jsonl(dev))
        z.writestr('v3_stats.json',json.dumps(stats,indent=2));z.writestr('README_V3.md',readme)
        z.writestr('verify_v3.py',VERIFY);z.writestr('build_sql_gpt_v3.py',Path(__file__).read_bytes())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for n in ['train_v2.jsonl','validation.jsonl','test.jsonl','tokenizer.json','dataset.py','schema.sql']:
            assert z.read(n)==original[n]
    print(json.dumps(stats,indent=2));print('Saved:',output)

if __name__=='__main__':
    build(sys.argv[1],sys.argv[2])
