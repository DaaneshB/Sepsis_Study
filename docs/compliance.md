# Research compliance

*Task 1 hand-in: research compliance documentation.*

This page records what allows this project to use MIMIC data, and the rules it follows.

## Approvals and training

| Item | Status |
|---|---|
| CITI training, "Data or Specimens Only Research" | Completed |
| PhysioNet credentialed account | Active |
| Data use agreement, MIMIC-IV v3.1 | BigQuery access granted |
| Data use agreement, MIMIC-IV-Note v2.2 | BigQuery access granted |
| CHOC or UCI ethics review (IRB) determination | To confirm with the mentor |
| Colab Pro on the UCI account for MIMIC notes | Approved |
| Health AI Developer Foundations terms, for MedGemma 2 | Accepted on Hugging Face |

Keep certificates and signed agreements outside this repo.

## Data

MIMIC-IV and MIMIC-IV-Note are deidentified records from Beth Israel Deaconess Medical Center. The project uses no CHOC patient data. Deidentified data still falls under the data use agreement, and so does every table derived from it.

## Rules and how each is enforced

| Rule | How it is enforced |
|---|---|
| MIMIC data stays in BigQuery and the Colab session | Real runs stop outside Colab, or when BigQuery reports an account that is not `@uci.edu` |
| No MIMIC data on GitHub | `scripts/check_repo_safety.py` runs before each commit and in GitHub Actions |
| No notes or model answers in a chatbot | Project rule. Only code, column names, error messages, and totals may be shared |
| Open-weight models only, run inside Colab | The model list in `src/sepsis_eval/config/panel.py`. No outside API is used |
| No counts of 1 to 10 in shared results | `src/sepsis_eval/merge/privacy/` withholds them |
| Unsure what a rule allows | Ask the mentor before acting |
| No attempt to identify a patient | Project rule, required by the data use agreement |
| Derived data is shared only through PhysioNet | Project rule. See [`reproducibility.md`](reproducibility.md) |

## Use of AI tools

AI tools helped write the code and documentation. They did not receive notes or patient rows.

## If MIMIC data leaks

Follow "If MIMIC data is ever committed" in the [`README.md`](../README.md).
