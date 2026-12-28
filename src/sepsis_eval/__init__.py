"""Evaluate open-weight language models on MIMIC-IV discharge notes.

Subpackages, in the order the study uses them:

config     study design, model panel, and the settings of one run
cohort     BigQuery helpers and the fixed test set (Step 4 and Step 6)
notes      note versions: outcome sections removed, demographic swaps
llm        prompts, model loading, answer parsing, health check (Step 6)
storage    where answers and run records are kept
runs       ask one model or several, resume, and report progress (Step 6)
metrics    precision, recall, F1, AUROC, calibration, McNemar tests (Step 6)
fairness   metrics by patient group and gaps against the rest (Step 7)
merge      combine finished runs into one results folder of totals
demo       invented notes and a stand-in model, for tests and the demo
"""
