# Reproduce the results

*Task 2 hand-in: reproducibility guide. Updated 12-28-2026. Some items are still open: see the end.*

This guide is for a researcher with their own PhysioNet credential.

**Start here:** finish the [setup guide](setup.md). Then do the steps below in order.

Each Colab step uses `notebooks/sepsis_eval.ipynb`. Set `STEP` in the first code cell, then choose **Runtime → Run all**.

| Order | Task | Setting | When | Runtime |
|---|---|---|---|---|
| 1 | 2 | `STEP = "demo"` | First | CPU |
| 2 | 2 | `STEP = "test_connection"` | After the demo | CPU |
| 3 | 3 | `sql/01` to `sql/05`, then `STEP = "check_data"` | After the connection works | CPU |
| 4 | 6 | `STEP = "build_test_set"` | Once, before any model run | CPU |
| 5 | 4 | `STEP = "explore"` | After the test set, before any model run | CPU |
| 6 | 6 | `STEP = "run_models"`, `SPLIT = "dev"` | After the test set | **GPU** |
| 7 | 6 | `STEP = "run_models"`, `SPLIT = "test"` | Once, after the prompts are final | **GPU** |
| 8 | 6 and 7 | `STEP = "merge_results"` | After every model finishes | CPU |

To repeat the reported numbers, skip order 6.

## 1. Run the demo with the same code

1. Set `GCP_PROJECT` to the project from the setup guide.
2. Leave `STEP = "demo"` and choose **Run all**. This also puts the code in Colab.
3. In a new cell, run `!git -C /content/Sepsis_Study checkout COMMIT_SHA`. The commit is in the run record.
4. Choose **Runtime → Restart session**.

**Check:** the output says `Demo mode`, every `complete` is True, and the merge says `FOR A LOOK ONLY`. A few unreadable answers are there on purpose.

A new Colab machine starts from the newest commit, so repeat this section there.

## 2. Build and check the cohort

1. Set `STEP = "test_connection"` and choose **Run all**. It must show two large numbers: admissions and discharge notes.
2. Run `sql/01_cohort.sql` to `sql/05_cohort_v2.sql` in the BigQuery console, in number order.
3. Set `STEP = "check_data"` and choose **Run all**.

**Check:** both "must be 0" rows are 0, and each count matches the [cohort definition](cohort_definition.md).

## 3. Build the test set

**Do this once.** Every model must read the same notes.

1. Set `STEP = "build_test_set"` and choose **Run all**.

**Check:** each outcome shows 50 and 50 for dev, and 400 and 400 for test. Every death cell in the second table shows 25 for dev and 200 for test. A wrong test set is stopped before it is saved.

## 4. Explore the notes

1. Set `STEP = "explore"` and choose **Run all**. Paste the Hugging Face **read** token when asked. It loads the tokenizers, not the models.

**Check:** the first row of the first table has 331,731 stays, and the tables show no count of 1 to 10.

## 5. Settle the prompts on dev

1. Choose **Runtime → Change runtime type → A100 or L4**.
2. **Pilot:** set `STEP = "run_models"`, `SPLIT = "dev"`, `MODELS = ["qwen2.5-7b"]`, and `LIMIT = 50`. Choose **Run all**.
3. Read `unparsed` and `errors_pending`. Stop if either is high.
4. **Read the five answers by hand** at the end of the section. Each should fit its question and quote real text. They hold note text, so never copy them.
5. **Full dev run:** set `LIMIT = None` and choose **Run all**. It continues from the pilot.
6. Repeat with `MODELS = "base"`, then with `MODELS = "added"`.
7. If the wording changed, raise `PROMPT_VERSION` in `src/sepsis_eval/llm/prompts.py`. The final version has no "draft" in its name.

**Check:** `complete` is True for all six models.

## 6. Run every model on test

1. Commit and push every change. Results from uncommitted code are never final.
2. Choose **Runtime → Disconnect and delete runtime**. **The old machine keeps the old code**, so a push alone changes nothing there.
3. Set `STEP = "run_models"`, `SPLIT = "test"`, `MODELS = "all"`, and `LIMIT = None`.
4. Choose **Run all** on an A100 or L4. Use the same GPU type for every model.

**Check:** `complete` is True for all six models. Some counts in that table can be 1 to 10, so it stays in Colab.

**If Colab disconnects:** choose **Run all** again with the same settings. Saved answers are skipped. Never run the same model in two tabs.

## 7. Score the models and compare groups

1. Set `STEP = "merge_results"` and `SPLIT = "test"`. Choose **Run all** on a CPU runtime.
2. Read the `README` in the results folder. It says whether the merge is final.
3. If it is final, set `SAVE_TO_DRIVE = True` and choose **Run all** again. Without this, Colab deletes the folder when it closes. The copy goes to `My Drive/sepsis_results` and holds totals only.
4. Compare the tables with the reported ones. Skip every row where `reported` is False.
5. For GitHub, copy only the `.md` files and the plots into `docs/results/`. The data-leak guard blocks every `.csv` file.

**Check:** each metric is within 0.02 of the reported value.

## What counts as a match

| Item | Standard |
|---|---|
| Cohort and label counts | Exact |
| Test-set ids | Exact |
| Model metrics, such as recall and F1 | Within 0.02 of the reported value |

Single answers may differ. The models never sample, but another GPU or library version can change a few tokens.

## Data

| Source | Version | BigQuery dataset | DOI |
|---|---|---|---|
| MIMIC-IV | 3.1 | `physionet-data.mimiciv_3_1_hosp`, `physionet-data.mimiciv_3_1_derived` | 10.13026/kpb9-mt58 |
| MIMIC-IV-Note | 2.2 | `physionet-data.mimiciv_note` | 10.13026/1n74-ne17 |

**Check first:** 331,731 stays must have a discharge summary (row 2 of `sql/06_check_all.sql`). `mimiciv_note` has no version in its name, so PhysioNet could change what it holds.

**Cite all four:**
1. **MIMIC-IV:** Johnson A, Bulgarelli L, Pollard T, et al. MIMIC-IV (version 3.1). PhysioNet, 2024. doi:10.13026/kpb9-mt58
2. **The MIMIC-IV paper:** Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data* 10, 1 (2023). doi:10.1038/s41597-022-01899-x
3. **MIMIC-IV-Note:** Johnson A, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV-Note: Deidentified free-text clinical notes (version 2.2). PhysioNet, 2023. doi:10.13026/1n74-ne17
4. **PhysioNet:** Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215-e220 (2000).

## Models

Each model is pinned to one Hugging Face commit in `src/sepsis_eval/config/panel.py`. **Don't change the pins.** Real runs refuse an unpinned model.

| Key | Repo | Revision |
|---|---|---|
| `qwen2.5-7b` (main) | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| `gemma4-12b` | `google/gemma-4-12B-it` | `43c9d014b231474fa7212dbb48a762566c2b255d` |
| `medgemma2` | `google/medgemma-2-E4B-it` | `394ee9f08c07a240872abc64a7b63e0bb8cbc13b` |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |

| Setting | Value |
|---|---|
| Decoding | Greedy: no sampling |
| Quantisation | 4-bit NF4 with `bitsandbytes`. gpt-oss-20b uses its own 4-bit MXFP4 weights |
| Note length cap | 16,384 tokens, one cap for every model. A longer note keeps its start and end, with a marker at the cut. Few notes should reach it: under 11 are over 60,000 characters. `truncated_notes` counts the cut note versions of each model |
| Output limit | 512 new tokens |
| Reasoning | gpt-oss-20b: low. Gemma 4: off by its chat template's default. MedGemma 2: default, to be checked at the first health check |
| Blank answers | Counted as wrong |

The code gives A100 and T4 runs different run ids when their number formats differ. It never mixes them within one run, and the merge warns when two models used different formats.

## Test set settings

The notebook already holds these values. **Don't change them.**

| Setting | Value |
|---|---|
| Stays per patient | One, picked by a seeded hash |
| Seed | 2027 |
| Share of stays set aside for dev | 0.30 |
| Dev notes per outcome | 50 positive and 50 negative |
| Test notes per outcome | 400 positive and 400 negative |
| Death | In each class, half of the stays have a sepsis code and half do not |

- Prompts and settings are chosen on dev only.
- The test split is scored once. Its numbers are the reported ones.
- Septic shock has the fewest positives: 2,870 with one stay per patient. About 2,000 of those are in the test share, which is enough.

## Where each run is recorded

Each session writes one row to `sepsis.llm_runs_v1`:

- **Code:** the commit, and whether it had uncommitted changes
- **Model:** the revision and generation settings
- **Data:** the cohort and test-set versions
- **Machine:** Python, package versions, and GPU
- **Progress:** start time, end time, and answer counts

Results from uncommitted code or an unpinned model are never final.

## What the merge hides

A shared count must be 0 or at least 11. The merge applies this rule by itself.

| Output | Hidden when |
|---|---|
| One cell: a model, outcome, arm, and note version | Any count behind it is 1 to 10. The whole cell is withheld |
| ROC and precision-recall curves | Always, because their steps are patient counts. AUROC and AUPRC bars replace them |
| A McNemar row, with its p-value | One of its four counts is 1 to 10, or either side is withheld |
| AUROC, AUPRC, Brier, and calibration of one score | A class has 1 to 10 notes without a probability |
| Death by sepsis, and patient groups | A small count in one group hides the metrics of every group. `fairness/group_sizes.csv` still shows how many notes each group has |

**Share one final results folder per test set.** Two folders on the same notes can be subtracted to reveal a small count. A merge is final only with all six models, all four outcomes, both arms, and all six note versions.

## What can be shared

- **Yes:** code, SQL, docs, tests on invented data, and totals.
- **No:** notes, model answers, and derived tables. These go only through PhysioNet, under the same agreement. A shared dataset with MIMIC in its name must be called `MIMIC-IV-Ext-...`.

## When something goes wrong

**Setup**

| Message | Fix |
|---|---|
| `git clone failed` | Check that the token can read the repo and that `BRANCH` exists |
| `Colab only` | Real steps don't run on a laptop. Open the notebook in Colab |
| `sign in with an @uci.edu account` | Restart the session and pick the UCI account |
| BigQuery "Access Denied" | Wrong account, or wrong `GCP_PROJECT` |
| `no GPU` | Runtime → Change runtime type → A100 or L4 |

**Models and results**

| Message | Fix |
|---|---|
| 401 or 403 from Hugging Face | Accept the model's terms and use a read token |
| Test-set labels no longer match | Set `COHORT_TABLE` to the version that the test set was built from |
| The merge refuses the runs | Read the reason it prints. It is often an unfinished run |
| `older swap rules` | Run each model again. Only the changed notes are asked |

## Still open

**Ask the mentor before the results are shared:**

| Question | Why it matters |
|---|---|
| May a table show a rate when it hides the count of 1 to 10 behind it? | In a simulation with 400 notes per class, a model that is right 90% of the time had its race, age, and insurance tables hidden almost every time. A good model makes few mistakes, so its counts are small |

**Finish before the reported run:**

| Item | State |
|---|---|
| Step 5: descriptive statistics report | Built, and waits for the first run of `STEP = "explore"` |
| Robustness edits, with flips and F1 drops | Not built |
| Biggest gaps for specificity, error rates, and calibration | Not built |
| LangTest suite | Not built. The pass marks in `config/study.py` are the guide's examples, to confirm with the mentor |

**Fill in after the pilot and the test run:**

| Item | Where it comes from |
|---|---|
| Python and package versions, pinned in `requirements.txt`, which the notebook then has to install | The setup cell of the pilot run |
| Final prompts. The version is now `p2-draft` | The dev run |
| Reasoning mode of MedGemma 2 | Its first health check |
| Commit of the reported run | The run record of the test run |
