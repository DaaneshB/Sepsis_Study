# Cohort definition

*Task 3 hand-in. Counts from `sepsis.cohort_v2`, built 12-23-2026. To reproduce them, run `sql/01` to `sql/05`, then `sql/06_check_all.sql`.*

One row is one hospital stay. Counts of 1 to 10 are shown as "<11".

## Who is included

| Step | Rule | Stays left |
|---|---|---|
| 1 | Every hospital stay in MIMIC-IV 3.1 | 546,028 |
| 2 | Has a discharge summary (`note_type = 'DS'`, not blank) | 331,731 |
| 3 | Adult: `anchor_age` + (admission year - `anchor_year`) is 18 or more | 331,731 |

Step 3 removes no stays. The youngest patient is 18. The cohort has 331,731 stays from 145,871 patients. If a stay has more than one discharge summary, the last one is kept.

## Labels

| Label | Rule | Positive stays | Share | One stay per patient |
|---|---|---|---|---|
| `label_bsi` | Blood culture growth, after the contaminant rule below | 8,218 | 2.5% | 3,065 |
| `label_bsi_any` | Blood culture growth of any organism | 12,361 | 3.7% | Not counted |
| `label_sepsis` | ICD-9 `038*`, `99591`, `99592`, `78552`, or ICD-10 `A40*`, `A41*`, `R6520`, `R6521` | 15,764 | 4.8% | 6,612 |
| `label_septic_shock` | ICD-9 `78552` or ICD-10 `R6521` | 6,104 | 1.8% | 2,870 |
| `label_death` | `hospital_expire_flag = 1` | 8,137 | 2.5% | 5,044 |

Of the 8,137 deaths, 2,895 have a sepsis code and 5,242 do not. MIMIC has no cause of death, so this split does not say what a patient died of.

The test set is drawn from one random stay per patient. The last column shows how many positives that leaves.

## Contaminant rule

- An organism that is not a common skin commensal counts from one blood culture.
- A common commensal counts only if the same organism grew in two or more separate cultures drawn on the same or the next day, and an antibiotic was started from 1 day before to 2 days after the first of them.

**Common commensals:** coagulase-negative staphylococci, *Corynebacterium* (not *diphtheriae*), *Cutibacterium* or *Propionibacterium*, *Bacillus* (not *anthracis*), *Micrococcus*, viridans streptococci, *Aerococcus*, and *Rhodococcus*.

**Details:**
- "The same organism" means the same name. A group name, such as "COAGULASE NEGATIVE", matches any member of its group.
- Rows marked NEGATIVE or CANCELLED are not growth.
- Nasal mupirocin, amphotericin, and anidulafungin do not count as antibiotics here.

**To confirm with the mentor:** this rule. `label_bsi_any` keeps the simpler rule, any organism, for comparison.

`sql/02_label_bsi.sql` has the full organism patterns.

## Known limits

- **Cultures with no stay id.** 279,602 of 627,404 blood cultures (45%) have no `hadm_id`. Each one is linked to a stay if it was drawn between ED arrival, or admission, and discharge. A culture outside every stay is not used. How many positives this adds is not counted yet.
- **No diagnosis codes.** 128 stays have none. They count as negative for sepsis and septic shock.
- **Sepsis labels are billing codes.** The optional check against `mimiciv_3_1_derived.sepsis3` has not been run.
- **Death fields.** The death flag and the time of death disagree in <11 stays. The flag and the discharge location disagree in 352 stays. The label uses the flag.
