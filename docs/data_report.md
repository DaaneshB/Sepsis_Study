# Data characterization report

*Task 3 hand-in: data characterization report. Made 12-23-2026. Counts are from `sepsis.cohort_v2`. Patient and note counts come from `sql/07_data_report.sql`.*

## Main points

- The cohort has 331,731 adult stays from 145,871 patients.
- Every outcome is rare. The most common, sepsis, is in 4.8% of stays.
- Every outcome still has enough positives for the planned test set of 400 and dev set of 50.
- 45% of blood cultures have no stay id, so the bloodstream infection label links those by draw time.

## Linkage

| Step | Count |
|---|---|
| All hospital stays in MIMIC-IV 3.1 | 546,028 |
| Stays with a discharge summary | 331,731 (60.8%) |
| Stays with diagnosis codes, of those | 331,603 (99.96%) |
| Stays with at least one blood culture | 135,034 (40.7%) |

## Outcomes

| Outcome | Positive stays | Share of cohort | Patients, one random stay each |
|---|---|---|---|
| Bloodstream infection | 8,218 | 2.5% | 3,065 |
| Sepsis | 15,764 | 4.8% | 6,612 |
| Septic shock | 6,104 | 1.8% | 2,870 |
| Death in hospital | 8,137 | 2.5% | 5,044 |

- 12,361 stays had blood culture growth of any organism. The contaminant rule removes 4,143 of them (33.5%).
- 2,895 deaths (35.6%) had a sepsis code, and 5,242 did not.
- 38.7% of sepsis stays had a septic shock code.

## Patients

Counts are hospital stays, so a patient with several stays counts more than once. Each group adds up to 331,731.

| Measure | Group | Stays |
|---|---|---|
| Sex | Female | 169,443 (51.1%) |
|  | Male | 162,288 (48.9%) |
| Age | 18-44 | 60,636 (18.3%) |
|  | 45-64 | 115,179 (34.7%) |
|  | 65 and over | 155,916 (47.0%) |
| Race, grouped | White | 229,944 (69.3%) |
|  | Black | 49,017 (14.8%) |
|  | Hispanic or Latino | 17,561 (5.3%) |
|  | Asian | 10,656 (3.2%) |
|  | Other | 12,450 (3.8%) |
|  | Missing or unknown | 12,103 (3.6%) |
| Insurance | Medicare | 164,376 (49.6%) |
|  | Private | 101,012 (30.4%) |
|  | Medicaid | 53,671 (16.2%) |
|  | Other | 8,811 (2.7%) |
|  | No charge | 59 (under 0.1%) |
|  | Missing | 3,802 (1.1%) |
| Admission type | Emergency ward (`EW EMER.`) | 142,641 (43.0%) |
|  | Observation admit | 51,968 (15.7%) |
|  | EU observation | 31,805 (9.6%) |
|  | Surgical same-day admission | 30,606 (9.2%) |
|  | Urgent | 29,573 (8.9%) |
|  | Direct emergency (`DIRECT EMER.`) | 18,687 (5.6%) |
|  | Direct observation | 11,860 (3.6%) |
|  | Elective | 9,929 (3.0%) |
|  | Ambulatory observation | 4,662 (1.4%) |

`sql/07_data_report.sql` holds the rule that groups MIMIC's race values.

## Notes and later deaths

| Measure | Result |
|---|---|
| Note length, median | About 9,850 characters |
| Note length, 25th to 75th percentile | About 7,500 to 12,800 characters |
| Notes under 1,000 characters | 31 |
| Notes over 60,000 characters | <11 |
| Stays followed by death within 30 days | 9,068 (2.8%) of the stays that ended alive |

BigQuery estimates the note-length percentiles, so they change slightly on each run.

## Data quality

- **Missing stay ids.** 279,602 of 627,404 blood cultures have no `hadm_id`. The cohort links them by draw time.
- **Missing codes.** 128 stays have no diagnosis codes and count as negative for sepsis.
- **Death fields.** The death flag and the time of death disagree in <11 stays. The flag and the discharge location disagree in 352.
- **Codes are not a clinical diagnosis.** The sepsis labels come from billing codes, which can miss cases that a clinician would call sepsis.

The rules behind each number are in [`cohort_definition.md`](cohort_definition.md).
