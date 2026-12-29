# Infrastructure architecture

*Task 2 hand-in: architecture diagram. Updated 12-28-2026.*

One rule shapes this design. **MIMIC data stays in BigQuery and the Colab session. Only code and totals leave.**

## Where the data lives

```mermaid
flowchart LR
    subgraph SENS["MIMIC data stays inside this box"]
        direction LR
        PN["PhysioNet BigQuery, read-only<br/>mimiciv_note, mimiciv_3_1_hosp,<br/>mimiciv_3_1_derived"]
        DS["Google Cloud project<br/>BigQuery dataset: sepsis<br/>cohort, test set, model answers, run records"]
        CO["Google Colab Pro, UCI account<br/>A100 or L4 GPU<br/>notes and models in session memory"]
        PN -->|"SQL in sql/01 to 05"| DS
        DS -->|"test-set notes"| CO
        CO -->|"answers, run records"| DS
    end
    HF["Hugging Face Hub<br/>open model weights"]
    GH["GitHub, private repo<br/>code, SQL, docs, tests on invented data"]
    RES["Shared results<br/>totals only, counts 1 to 10 withheld"]
    LAP["Laptop<br/>code and invented data only"]
    HF -->|"weights, download only"| CO
    GH -->|"code"| CO
    LAP <-->|"code, after the data-leak guard"| GH
    PN -->|"totals, to test and check"| CO
    CO ==>|"final merge only,<br/>through Google Drive"| RES
    RES -->|"summary tables and plots"| GH
    classDef sens fill:#fde8e4,stroke:#b3412e,color:#222
    classDef open fill:#e8f1fb,stroke:#2f6db3,color:#222
    class PN,DS,CO sens
    class HF,GH,RES,LAP open
    style SENS fill:#fff8f6,stroke:#b3412e,stroke-width:2px,color:#222
```

Red boxes hold MIMIC data or tables derived from it. Blue boxes never do. No arrow goes from a red box to a chatbot, a paid service, or an outside API, because the project uses none with MIMIC data.

## How a result is made

Every `STEP` below is a setting in the one notebook, `notebooks/sepsis_eval.ipynb`.

```mermaid
flowchart TB
    SQL["sql/01 to 05<br/>cohort and four labels"] --> COH[("cohort_v2<br/>one row per stay")]
    COH -->|"one random stay per patient"| SAM["STEP = build_test_set<br/>seeded, balanced, dev and test"]
    SAM --> TS[("test_set_v1<br/>frozen, never rebuilt")]
    TS --> EXP["STEP = explore<br/>describes the notes, totals only"]
    COH --> EXP
    TS --> N1
    COH -->|"notes"| N1
    subgraph N1["STEP = run_models, once per model"]
        direction LR
        V["6 note versions<br/>original, outcome sections removed,<br/>sex, race, age, insurance swaps"]
        A["Arm A<br/>question on the full note"]
        B["Arm B<br/>model writes a summary,<br/>then question on the summary"]
        V --> A
        V --> B
    end
    N1 --> OUT[("llm_outputs_v1<br/>one row per answer")]
    N1 --> RUN[("llm_runs_v1<br/>commit, versions, GPU, counts")]
    OUT --> N2["STEP = merge_results<br/>checks runs, metrics, tests, fairness gaps"]
    RUN --> N2
    N2 --> RES["Results folder<br/>totals only, then docs/results/"]
    classDef tab fill:#fde8e4,stroke:#b3412e,color:#222
    classDef code fill:#ffffff,stroke:#555,color:#222
    classDef open fill:#e8f1fb,stroke:#2f6db3,color:#222
    class COH,TS,OUT,RUN tab
    class SQL,SAM,EXP,V,A,B,N2 code
    class RES open
    style N1 fill:#f6f6f6,stroke:#555,color:#222
```

Red cylinders are tables in the `sepsis` dataset. White boxes are code in this repo.

**Not built yet:**
1. The robustness edits, with their flips and F1 drops.
2. The LangTest suite.
3. The gaps for specificity, error rates, and calibration, and a separate comparison by ethnicity.
4. The masking of death wording in the notes.

## Which code does what

Each folder in `src/sepsis_eval/` does one job. The notebook calls them in this order.

| Folder | Job | Guide step |
|---|---|---|
| `config/` | Study design, model list, and the settings of one run | All |
| `cohort/` | BigQuery queries and the test set | 4 and 6 |
| `explore/` | Tables that describe the notes, with small counts hidden | 5 |
| `notes/` | Note versions: outcome sections removed, demographic swaps | 6 and 7 |
| `llm/` | Prompts, model loading, answer parsing, health check | 6 |
| `runs/`, `storage/` | Ask the models, save the answers, resume after a disconnect | 6 |
| `metrics/` | Precision, recall, F1, AUROC, calibration, McNemar tests | 6 |
| `fairness/` | Metrics by patient group, and the gaps between groups | 7 |
| `merge/` | Combine finished runs into one results folder of totals | 6 and 7 |
| `demo/` | Invented notes and a stand-in model | 3 |

## Components

| Component | Job | Holds MIMIC data? |
|---|---|---|
| PhysioNet BigQuery (`physionet-data`) | Source tables, read-only | Yes |
| Google Cloud project, dataset `sepsis` | Cohort, test set, model answers, run records | Yes, derived tables are sensitive |
| Google Colab Pro, UCI account | Runs the notebook, models, and scoring | Yes, in session memory |
| Hugging Face Hub | Model weights, download only | No |
| GitHub `DaaneshB/Sepsis_Study`, private | Code, SQL, docs, tests, totals | No, never |
| Laptop | Code editing and tests on invented data | No, never |

## Dataset names

Use the versioned names. The unversioned `mimiciv_hosp` and `mimiciv_icu` return "Access Denied" for this project.

| Dataset | Used for |
|---|---|
| `physionet-data.mimiciv_note` | Discharge summaries, the text the models read |
| `physionet-data.mimiciv_3_1_hosp` | Stays, patients, blood cultures, diagnosis codes, deaths |
| `physionet-data.mimiciv_3_1_derived` | `antibiotic`, for the blood-culture contaminant rule |

## Security controls

1. **One identity.** BigQuery and Colab run under a UCI account. A real step first asks BigQuery which account is signed in. It stops unless the account ends in `@uci.edu`.
2. **A data-leak guard.** `scripts/check_repo_safety.py` runs before each commit and again in GitHub Actions. It blocks data files, notebook outputs, and access tokens. It also blocks a file with 50 or more MIMIC-style ids, and warns from 5.
3. **Open-weight models only.** They run inside Colab.
4. **Totals only.** Every shared table withholds counts of 1 to 10, and any cell that would reveal one by subtraction.
5. **Versioned tables.** A derived table is never overwritten. A change creates the next version, such as `cohort_v3`.
