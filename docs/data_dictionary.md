# Data dictionary

*Task 3 hand-in. Describes `sepsis.cohort_v2`. One row is one hospital stay.*

"hosp" means `physionet-data.mimiciv_3_1_hosp`. "note" means `physionet-data.mimiciv_note`. "derived" means `physionet-data.mimiciv_3_1_derived`.

| Column | Type | Source | Rule | Notes |
|---|---|---|---|---|
| `hadm_id` | INT64 | hosp.admissions | Stay id | Unique in this table |
| `subject_id` | INT64 | hosp.admissions | Patient id | Repeats when a patient has several stays |
| `note_id` | STRING | note.discharge | Id of the discharge summary used | The last one, if a stay has more than one |
| `note_text` | STRING | note.discharge | Full text of the summary | Sensitive. Never leaves BigQuery and Colab |
| `label_bsi` | INT64, 0 or 1 | hosp.microbiologyevents, derived.antibiotic | Blood culture growth, after the contaminant rule | Main bloodstream infection label |
| `label_sepsis` | INT64, 0 or 1 | hosp.diagnoses_icd | Any sepsis code | 0 when a stay has no codes |
| `label_septic_shock` | INT64, 0 or 1 | hosp.diagnoses_icd | ICD-9 `78552` or ICD-10 `R6521` | Always a subset of `label_sepsis` |
| `label_death` | INT64, 0 or 1 | hosp.admissions | `hospital_expire_flag = 1` | Death in hospital only |
| `label_bsi_any` | INT64, 0 or 1 | hosp.microbiologyevents | Growth of any organism | For comparison with `label_bsi` |
| `culture_drawn` | INT64, 0 or 1 | hosp.microbiologyevents | At least one blood culture linked to the stay | |
| `age` | INT64 | hosp.patients, hosp.admissions | `anchor_age` + (admission year - `anchor_year`) | MIMIC groups the oldest patients: an `anchor_age` over 89 is stored as 91 |
| `age_group` | STRING | Computed from `age` | `18-44`, `45-64`, or `65+` | Fairness group |
| `sex` | STRING | hosp.patients, column `gender` | As recorded, `F` or `M` | Fairness group |
| `race` | STRING | hosp.admissions | As recorded. Also holds ethnicity | `src/sepsis_eval/fairness/` groups it as White, Black, or Other or unknown. Hispanic, Latino, and Asian patients are in the last group |
| `insurance` | STRING | hosp.admissions | As recorded | `src/sepsis_eval/fairness/` groups it as Medicare, Medicaid, or Private or other. A missing value is in the last group |
| `admission_type` | STRING | hosp.admissions | As recorded | For the exploratory analysis |
| `died_within_30d_after` | INT64, 0 or 1 | hosp.patients, column `dod` | Died 0 to 30 days after a discharge alive | Context only, not an outcome |

The full code lists and the contaminant rule are in [`cohort_definition.md`](cohort_definition.md).

## Working tables

`sql/05_cohort_v2.sql` joins four tables on `hadm_id`: `stays_v1`, `bsi_v2`, `icd_v1`, and `death_v1`. These six columns stay in the working tables.

| Column | Table | Meaning |
|---|---|---|
| `admittime` | `stays_v1` | Time of admission |
| `dischtime` | `stays_v1` | Time of discharge |
| `edregtime` | `stays_v1` | Time of arrival in the emergency department. With the two times above, it links a culture to a stay |
| `has_icd_codes` | `icd_v1` | 1 if the stay has any diagnosis code |
| `has_deathtime` | `death_v1` | 1 if `deathtime` is filled in |
| `discharged_died` | `death_v1` | 1 if `discharge_location` is `DIED` |
