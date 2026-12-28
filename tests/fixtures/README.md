# Test fixtures

Put small, invented files for the tests here. Never copy or reword a real MIMIC note.

`scripts/check_repo_safety.py` enforces two rules:

- Each file is under 50 KB, and its type is `.csv`, `.tsv`, `.jsonl`, or plain text.
- No file has an 8-digit number that starts with 1, 2, or 3, because MIMIC ids look like that. Use short ids such as `p001`, and write dates with dashes.
