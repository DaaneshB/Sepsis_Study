# Sepsis outcomes in MIMIC-IV notes: an LLM evaluation

**Start here:**
- **To set up from zero:** follow the [setup guide](docs/setup.md).
- **To run the study or check the numbers:** follow the [reproducibility guide](docs/reproducibility.md).
- **To see how it fits together:** open the [architecture page](docs/architecture.md).

## The question

Can free, open-weight language models find four outcomes in hospital discharge notes?

1. Bloodstream infection
2. Sepsis
3. Septic shock
4. Death in hospital, with and without sepsis

Each model answers twice: from the full note (Arm A), and from its own summary of the note (Arm B). The study then compares the answers across race, sex, age, and insurance groups.

**Hypothesis:** scores fall as the questions get harder, most with summaries.

## From raw data to results

| Step | What happens | Code | Hand-in |
|---|---|---|---|
| Task 1 | Approvals and data rules | | [Compliance page](docs/compliance.md) |
| Steps 1 to 3 | Get access, connect Colab to BigQuery | `src/sepsis_eval/colab.py` | [Architecture](docs/architecture.md), [setup guide](docs/setup.md), [reproducibility guide](docs/reproducibility.md) |
| Step 4 | Build the cohort and four labels | [`sql/`](sql/) | [Cohort definition](docs/cohort_definition.md), [data dictionary](docs/data_dictionary.md), [data report](docs/data_report.md) |
| Step 5 | Explore the notes | [`sql/08_explore.sql`](sql/08_explore.sql), `explore/` | The Step 5 section of the notebook. Not started: descriptive statistics report, which needs the first run |
| Task 5 | Review the literature | | Not started: annotated bibliography, review talk, gap assessment |
| Step 6 | Run the models, then score them | `llm/`, `runs/`, `metrics/`, `merge/`. The robustness edits are not built | Not started: four benchmarks, which need the model runs |
| Step 7 | Compare patient groups | `notes/swaps/`, `fairness/`. Partly built: see below | Not started: LangTest fairness suite |
| Share | Write up the study | | Not started: poster, manuscript |

The folders in steps 5 to 7 are inside `src/sepsis_eval/`. Everything runs from one notebook, [`notebooks/sepsis_eval.ipynb`](notebooks/sepsis_eval.ipynb).

**Step 7 so far:** the scores of each group, the recall gap, the positive-rate gap, and a demographic swap test. The gaps for specificity, error rates, and calibration are not built. Neither is LangTest.

## My study choices

- **Contaminant rule.** I count a common skin commensal as a bloodstream infection only when it grew in two separate cultures and an antibiotic was started. One positive culture is often contamination.
- **One stay per patient.** I draw the test set from one random stay per patient, so no patient is in both the dev and test sets.
- **400 positive and 400 negative notes per outcome.** The small-count rule hides a score with 1 to 10 mistakes behind it. With 400 positives, it can show a recall up to 0.97. With 200, it would stop at 0.94.
- **Deaths split evenly by sepsis code.** Only about 3% of survivors have one. Without the split, a comparison of death with and without sepsis would be hidden. The overall death scores describe this mix, not all hospital stays.
- **Three models added.** Qwen2.5-7B is the main model, with Llama-3.1-8B and Mistral-7B as comparisons. I added Gemma 4 12B, MedGemma 2 E4B, and gpt-oss-20b.
- **Ethnicity is not compared separately yet.** MIMIC keeps it in the race field. Hispanic and Latino patients are 5.3% of stays, so about 42 of 800 test notes per outcome. A group that small would nearly always have a count of 1 to 10, which hides the whole race table. They count in "Other or unknown".
- **Blank answers count as wrong.** A model that gives no usable answer did not find the outcome.
- **Counts of 1 to 10 are never shared.** The merge step also hides any number that would let such a count be worked out.

## Data

- MIMIC-IV 3.1 and MIMIC-IV-Note 2.2, read in BigQuery
- Datasets: `physionet-data.mimiciv_note`, `physionet-data.mimiciv_3_1_hosp`, `physionet-data.mimiciv_3_1_derived`
- Study tables: the `sepsis` dataset of a private Google Cloud project

**Data rules:**
1. No MIMIC text or patient rows in this repo, in issues, or in a chatbot.
2. Report totals, never single patients. Show counts of 1 to 10 as "<11".
3. Share derived tables and model answers only through PhysioNet.
4. Use the UCI account, never a personal Gmail.
5. Use only free, open-weight models that run inside Colab.
6. If unsure, ask the mentor first.

## Work on the code

Set up once per clone, in a folder **outside OneDrive**:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS or Linux:     source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pre_commit install
```

Run these before each commit. The tests use invented data only.

```bash
python -m pytest
python scripts/check_repo_safety.py
```

**Never** use `git commit --no-verify` or `git add -f`. Both skip the data-leak guard.

## Before every push

1. The repo page on GitHub says **Private**.
2. `git status` is clean.
3. `python scripts/check_repo_safety.py` passes.
4. `python scripts/check_history.py --all HEAD` passes.

## If MIMIC data is ever committed

A deleted file stays in Git history. Do these in order:

1. **Stop.** Don't push again or open a pull request.
2. Make sure the repo is private.
3. Tell the mentor, who decides whether to report it under the PhysioNet data use agreement.
4. Remove the file from **all history**: `pip install git-filter-repo`, then `git filter-repo --path <file> --invert-paths`. Force-push every affected branch.
5. Ask GitHub Support to purge cached views and pull-request refs.

## Sources

- **Data:** MIMIC-IV, MIMIC-IV-Note, and PhysioNet. The full citations are in the [reproducibility guide](docs/reproducibility.md#data).
- **Fairness gaps and the swap test** follow Zhou, Di Eugenio, and Cheng, [COLING 2025](https://aclanthology.org/2025.coling-main.485).
- **Checking model answers against clinical notes** draws on Pak et al., [2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12552932/), and Rodriguez-Nava et al., [2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11883649/).
- **The run, parsing, and statistics code** started from my earlier project, `DaaneshB/Research-Folder`.
