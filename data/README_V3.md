# SQL-GPT V3 — training data handoff
V3 extends all 1522 V2 training records with 662 targeted examples (total 2184). The original tokenizer, Dataset/DataLoader, database schema, validation and test files are unchanged. V2 training data is included for comparison.

## Before training
Extract this ZIP, install `tokenizers` and `torch` if needed, run `python verify_v3.py` from the extracted folder. This check was not executed in the generation environment. Use train_v3.jsonl with make_loader and the existing architecture (vocab 714, context 256, batch 32; labels already shifted; ignore index -100).

## Suggested experiment
Load the best V2 weights with a fresh optimizer, start at learning rate 1e-4 for 5–10 additional epochs, keep the best checkpoint separately. Choose the model using validation and development checks; retain V2 as fallback. Evaluate V2 and V3 using identical inference settings, populated database and the same evaluation questions. Report exact match, SQL validity, execution accuracy and per-family results. The old test set is a legacy regression benchmark because failures have already been inspected. dev_regression.jsonl includes reported errors and new wording/ranges; it is not an independent final benchmark. Ask QA for a fresh blind test. Compare ordered rows for sorting; check both BETWEEN bounds and boundary rows. Do not claim accuracy before testing.

## Reproducibility
build_sql_gpt_v3.py takes the original V2 ZIP and an output ZIP path. The generator keeps all V2 records and rejects new exact question/SQL overlaps with legacy validation/test. Semantic overlap is still possible. New SQL executed successfully on a populated fictional database. No model was trained here. Numeric copying may still fail; if so, consider explicit value placeholders and deterministic, parameterized value restoration as a separate model/data/inference revision.
