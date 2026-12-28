# Set up the research environment

*Task 2 hand-in: environment setup guide. Updated 12-28-2026.*

**Start here:** do section 1 now. PhysioNet must grant access before section 2 works.

The result is a working demo and a tested connection to MIMIC-IV. No earlier setup is needed.

| Section | Result |
|---|---|
| 1 | MIMIC access |
| 2 | BigQuery ready |
| 3 | The code on a laptop, tested |
| 4 | A demo run in Colab |
| 5 | Access to the models |
| 6 | Colab connected to MIMIC-IV, and a GPU for real runs |

**Each section ends with a check. Don't go on until it passes.**

Replace `UCInetID@uci.edu` with a UCI account, and `PROJECT_ID` with a Google Cloud project ID.

**Rules for every step:**
1. Never paste MIMIC notes or model answers into a chatbot, an email, or a GitHub issue.
2. Never download MIMIC data to a laptop.
3. Never use a personal Gmail account.

## 1. Get access to MIMIC on PhysioNet

**Needed first:** a credentialed PhysioNet account and the CITI training "Data or Specimens Only Research".

1. Sign in at `physionet.org`.
2. Open **Settings → Cloud**, enter `UCInetID@uci.edu`, and select **Save**.
3. Reload the page and confirm that the address is still there. Verify the address if PhysioNet asks.
4. Open the MIMIC-IV v3.1 page, `physionet.org/content/mimiciv/3.1`, and sign the data use agreement.
5. Under **Files**, select **Request access using Google BigQuery**.
6. Repeat steps 4 and 5 on the MIMIC-IV-Note v2.2 page, `physionet.org/content/mimic-iv-note/2.2`.

**Check:** each page says that BigQuery access was granted to `UCInetID@uci.edu`.

## 2. Set up BigQuery

1. Open `console.cloud.google.com/bigquery` and confirm that the account at the top right is `UCInetID@uci.edu`. Accept the Google Cloud terms if a window asks.
2. Create a project, or select an existing one. Add billing. The mentor knows which billing account to use. A new account may get free trial credit. The top bar must show the project name.
3. Select **+ Add data → Star a project by name** and enter `physionet-data`. Select the arrow next to it: `mimiciv_note`, `mimiciv_3_1_hosp`, and `mimiciv_3_1_derived` must be in the list.
4. Next to the new project, open the **⋮** menu and select **Create dataset**.
5. Set the dataset ID to `sepsis` and the location to **US (multiple regions)**. **Any other location fails**, because MIMIC is in the US location.
6. Run each test query on its own.

```sql
SELECT COUNT(*) AS n_discharge_notes FROM `physionet-data.mimiciv_note.discharge`;
```

```sql
SELECT COUNT(*) AS n_admissions FROM `physionet-data.mimiciv_3_1_hosp.admissions`;
```

```sql
SELECT COUNT(*) AS n_antibiotic_orders FROM `physionet-data.mimiciv_3_1_derived.antibiotic`;
```

**Check:** each query returns one large number, and `sepsis` is listed under the project.

| Problem | Fix |
|---|---|
| "Access Denied" | The browser is on another Google account, or the dataset name has no version. Use `mimiciv_3_1_hosp`, not `mimiciv_hosp`. |
| "Not found" | Copy the dataset name from the Explorer panel. |
| "Not found: Dataset ... in location" | The `sepsis` dataset is not in the US location. Create it again there. |
| Only `eicu_crd_demo` and `mimiciii_demo` are listed | PhysioNet has not granted access yet. Go back to section 1. |
| Still stuck | Ask the mentor, or read MIT's [BigQuery guide](https://mimic.mit.edu/docs/gettingstarted/cloud/bigquery.html). |

## 3. Get and test the code

**Needed first:** Git, Python 3.11 or 3.12, and access to the private repo.

Use a folder **outside OneDrive**. Syncing can corrupt a Git repo.

In Windows PowerShell:

```powershell
git clone https://github.com/DaaneshB/Sepsis_Study.git
cd Sepsis_Study
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pre_commit install
python -m pytest -q
python scripts/check_repo_safety.py
```

- **macOS or Linux:** use `source .venv/bin/activate` instead of the `Activate.ps1` line.
- **PowerShell blocks the script:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

**Check:** `pytest` reports no failures, and the last command prints `Repo safety check passed`. The tests use invented data only.

`pre_commit install` turns on the data-leak guard for each commit. **Never** bypass it with `git commit --no-verify` or `git add -f`.

## 4. Run the demo in Colab

Needs no GPU and no MIMIC access. The notes and the model are invented.

1. Create a GitHub token that can read the repo.
   - **Repo owner:** a fine-grained token with read access to its contents.
   - **Collaborator:** a classic token with the `repo` scope.
2. Open `colab.research.google.com` and sign in as `UCInetID@uci.edu`.
3. Select **File → Upload notebook** and choose `notebooks/sepsis_eval.ipynb` from the clone.
4. Leave `STEP = "demo"` and select **Runtime → Run all**.
5. Paste the GitHub token when asked. The notebook does not save it.

**Check:** the output says `Demo mode: invented notes and a fake model`, and `complete` is True for all three models.

## 5. Get access to the models

1. Create a Hugging Face account and a **read** access token.
2. Open the page of each gated model and accept its terms.

| Model | Hugging Face page | Terms |
|---|---|---|
| Qwen2.5-7B-Instruct, the main model | `Qwen/Qwen2.5-7B-Instruct` | Apache 2.0, not gated |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | **Gated.** Llama 3.1 Community License |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | Apache 2.0, not gated |
| Gemma 4 12B | `google/gemma-4-12B-it` | Apache 2.0, not gated |
| MedGemma 2 E4B | `google/medgemma-2-E4B-it` | **Gated.** Health AI Developer Foundations terms |
| gpt-oss-20b | `openai/gpt-oss-20b` | Apache 2.0, not gated |

**Never** write the token in a cell or a file. The notebook asks for it and keeps it in session memory.

**Check:** the Llama 3.1 and MedGemma 2 pages both say that access was granted.

## 6. Prepare Colab for real runs

**Needed first:** Colab Pro on the UCI account.

1. In the notebook, set `GCP_PROJECT` to `PROJECT_ID` and `STEP = "test_connection"`.
2. Select **Runtime → Run all**. In the Google window, pick `UCInetID@uci.edu` and select **Allow**.
3. Read the end of the "Connect" section. **Two large numbers mean that MIMIC-IV is connected:** admissions and discharge notes.
4. For model runs, select **Runtime → Change runtime type** and choose an **A100** or **L4** GPU.

**Check:** the two counts match the ones from section 2, and `!nvidia-smi` in a cell lists the GPU.

**To save a change to the notebook:**
1. Select **Edit → Clear all outputs**.
2. Select **File → Download → Download .ipynb** and replace `notebooks/sepsis_eval.ipynb` in the clone.
3. Commit from the clone, so that the data-leak guard runs. Don't use **Save a copy in GitHub**, because it skips the guard.

**Next:** follow the steps in the [reproducibility guide](reproducibility.md).
