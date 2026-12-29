# Descriptive statistics report

*Task 4 hand-in: descriptive statistics of the notes. Made 12-28-2026 from `STEP = "explore"` in the notebook. BigQuery estimates the medians and percentiles, so they change slightly on each run.*

## Main points

- **The notes often name the answer.** 99.7% of the notes of patients who died use a word such as "expired". 67.0% of the sepsis notes say "sepsis".
- **Many positive notes do not name it.** 26.0% of the bloodstream infection notes, 33.0% of the sepsis notes, and 44.6% of the septic shock notes never use the outcome's own words.
- **Missing race is not random.** Stays with no known race are 3.6% of the cohort and 16.1% of the deaths.
- **One service dominates.** General medicine has 44.4% of the stays and 75.3% of the sepsis positives.
- **The notes fit the models.** No test-set note is over any model's input limit.

## Outcomes by patient group

Each cell has the number of stays with the outcome, and their share of the group's stays. A patient with several stays counts more than once.

| Group | Stays | Bloodstream infection | Sepsis | Septic shock | Death in hospital |
|---|---|---|---|---|---|
| **All stays** | 331,731 | 8,218 (2.5%) | 15,764 (4.8%) | 6,104 (1.8%) | 8,137 (2.5%) |
| Age 18-44 | 60,636 | 1,093 (1.8%) | 1,708 (2.8%) | 507 (0.8%) | 433 (0.7%) |
| Age 45-64 | 115,179 | 2,815 (2.4%) | 4,930 (4.3%) | 1,871 (1.6%) | 2,006 (1.7%) |
| Age 65 and over | 155,916 | 4,310 (2.8%) | 9,126 (5.9%) | 3,726 (2.4%) | 5,698 (3.7%) |
| Female | 169,443 | 3,603 (2.1%) | 7,168 (4.2%) | 2,753 (1.6%) | 3,784 (2.2%) |
| Male | 162,288 | 4,615 (2.8%) | 8,596 (5.3%) | 3,351 (2.1%) | 4,353 (2.7%) |
| White | 229,944 | 5,705 (2.5%) | 10,885 (4.7%) | 4,177 (1.8%) | 5,285 (2.3%) |
| Black | 49,017 | 1,192 (2.4%) | 1,988 (4.1%) | 656 (1.3%) | 754 (1.5%) |
| Hispanic or Latino | 17,561 | 403 (2.3%) | 646 (3.7%) | 210 (1.2%) | 227 (1.3%) |
| Asian | 10,656 | 289 (2.7%) | 599 (5.6%) | 216 (2.0%) | 289 (2.7%) |
| Other race | 12,450 | 287 (2.3%) | 581 (4.7%) | 191 (1.5%) | 271 (2.2%) |
| Race missing or unknown | 12,103 | 342 (2.8%) | 1,065 (8.8%) | 654 (5.4%) | 1,311 (10.8%) |
| Medicare | 164,376 | 4,568 (2.8%) | 9,575 (5.8%) | 3,900 (2.4%) | 5,470 (3.3%) |
| Private insurance | 101,012 | 1,980 (2.0%) | 3,366 (3.3%) | 1,189 (1.2%) | 1,368 (1.4%) |
| Medicaid | 53,671 | 1,370 (2.6%) | 2,376 (4.4%) | 847 (1.6%) | 873 (1.6%) |
| Other insurance | 8,811 | 235 (2.7%) | 340 (3.9%) | 117 (1.3%) | 207 (2.3%) |
| Insurance missing | 3,802 | 64 (1.7%) | 105 (2.8%) | 51 (1.3%) | 217 (5.7%) |
| No charge | 59 | 1 (1.7%) | 2 (3.4%) | 0 (0.0%) | 2 (3.4%) |

**Small groups:** Asian, Hispanic or Latino, other, and unknown race are each under 6% of stays. The "no charge" group has 59 stays, too few to compare. These rates are not adjusted, so age may explain part of a difference between insurance or race groups.

## Note types

| Note type | All of MIMIC-IV-Note | Stays in the cohort |
|---|---|---|
| Discharge summary | 331,793 | 331,731, one per stay |
| Radiology report | 2,321,355 | 1,068,672, not used |

The study uses discharge summaries only.

## Note length

The median note has 1,501 words. The middle half has 1,136 to 1,952 words.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"plotColorPalette": "#267ee0"}}}}%%
xychart-beta
    title "Words per discharge summary, in groups of 500"
    x-axis "Words, start of the group" ["0", "500", "1,000", "1,500", "2,000", "2,500", "3,000", "3,500", "4,000", "4,500", "5,000+"]
    y-axis "Notes" 0 --> 120000
    bar [3746, 52099, 109673, 89883, 46322, 18594, 6819, 2624, 1071, 471, 429]
```

- **Very short:** 11 notes have under 100 words. 3,746 notes (1.1%) have under 500.
- **Very long:** 429 notes (0.1%) have 5,000 words or more.

## Clinical specialties and how the notes differ

The specialty is the first service of the stay.

| First service | Stays | Bloodstream infection | Sepsis | Septic shock | Death in hospital | Words, median | Names a hospital course |
|---|---|---|---|---|---|---|---|
| General medicine (`MED`) | 147,237 | 5,426 (3.7%) | 11,873 (8.1%) | 4,589 (3.1%) | 4,276 (2.9%) | 1,627 | 86.8% |
| General surgery (`SURG`) | 32,632 | 786 (2.4%) | 1,058 (3.2%) | 509 (1.6%) | 382 (1.2%) | 1,186 | 93.3% |
| Cardiac medicine (`CMED`) | 30,561 | 409 (1.3%) | 665 (2.2%) | 360 (1.2%) | 917 (3.0%) | 1,767 | 85.8% |
| Oncology (`OMED`) | 21,887 | 746 (3.4%) | 1,046 (4.8%) | 241 (1.1%) | 798 (3.6%) | 1,695 | 81.8% |
| Orthopedics (`ORTHO`) | 18,282 | 92 (0.5%) | 157 (0.9%) | 46 (0.3%) | 66 (0.4%) | 1,099 | 98.2% |
| Neurology (`NMED`) | 17,940 | 150 (0.8%) | 163 (0.9%) | 49 (0.3%) | 615 (3.4%) | 1,794 | 95.2% |
| Neurosurgery (`NSURG`) | 11,145 | 116 (1.0%) | 100 (0.9%) | 40 (0.4%) | 508 (4.6%) | 1,143 | 97.7% |
| Vascular surgery (`VSURG`) | 8,902 | 100 (1.1%) | 150 (1.7%) | 63 (0.7%) | 141 (1.6%) | 1,265 | 91.1% |
| Psychiatry (`PSYCH`) | 7,545 | 0 (0.0%) | 2 (under 0.1%) | 0 (0.0%) | 1 (under 0.1%) | 1,984 | 85.8% |
| Cardiac surgery (`CSURG`) | 7,337 | 94 (1.3%) | 106 (1.4%) | 55 (0.7%) | 112 (1.5%) | 1,377 | 95.3% |
| Trauma (`TRAUM`) | 6,282 | 86 (1.4%) | 100 (1.6%) | 46 (0.7%) | 244 (3.9%) | 1,246 | 96.0% |
| Gynecology (`GYN`) | 5,464 | 39 (0.7%) | 63 (1.2%) | 11 (0.2%) | 8 (0.1%) | 961 | 98.0% |
| Urology (`GU`) | 4,829 | 100 (2.1%) | 141 (2.9%) | 34 (0.7%) | 11 (0.2%) | 1,016 | 97.3% |
| Obstetrics (`OBS`) | 3,928 | 24 (0.6%) | 38 (1.0%) | 8 (0.2%) | 4 (0.1%) | 699 | 89.6% |
| Thoracic surgery (`TSURG`) | 3,844 | 34 (0.9%) | 71 (1.8%) | 42 (1.1%) | 48 (1.2%) | 1,186 | 97.6% |
| Plastic surgery (`PSURG`) | 2,989 | 13 (0.4%) | 19 (0.6%) | 6 (0.2%) | 2 (0.1%) | 1,042 | 97.8% |
| Services under 1,000 stays | 927 | 3 (0.3%) | 12 (1.3%) | 5 (0.5%) | 4 (0.4%) | 929 | 94.4% |

- **Length:** psychiatry notes have a median of 1,984 words, and obstetrics notes 699.
- **Structure:** the median note has 44 headings, from 28 in urology to 51 in cardiac surgery.
- **Hospital course:** 89.5% of notes contain the words "hospital course". The lowest share is oncology, at 81.8%.
- **Discharge diagnosis:** 96.1% of notes contain these words. The lowest share is cardiac surgery, at 89.3%.

## Data quality

| Check | Count |
|---|---|
| Empty discharge notes, or notes with no stay id | 0 |
| Notes whose stay is not in MIMIC-IV 3.1, left out | 62 |
| Stays with a missing label, age, sex, or admission type | 0 |
| Stays with missing insurance | 3,802 (1.1%) |
| Stays with missing or unknown race | 12,103 (3.6%) |
| Stays with no blood culture, counted as negative for bloodstream infection | 196,697 (59.3%) |
| Stays with no diagnosis codes, counted as negative for sepsis and septic shock | 128 |

Every stay has a label, but a negative label can mean that nobody tested.

## Give-away words

A high share means that a model can copy the answer from the note.

| Outcome | Words searched for | Positive notes that say it | Negative notes that say it |
|---|---|---|---|
| Bloodstream infection | bacteremia, bacteremic, bloodstream infection | 6,081 of 8,218 (74.0%) | 11,460 of 323,513 (3.5%) |
| Sepsis | sepsis | 10,558 of 15,764 (67.0%) | 8,653 of 315,967 (2.7%) |
| Septic shock | septic shock | 3,384 of 6,104 (55.4%) | 1,533 of 325,627 (0.5%) |
| Death in hospital | expired, deceased, passed away, time of death | 8,116 of 8,137 (99.7%) | 21,133 of 323,594 (6.5%) |

- **A word search is not a diagnosis.** A note can say "no sepsis", or "deceased" about a relative. The search does not tell these apart.
- **The word alone is a weak sign.** Of the 19,211 notes that say "sepsis", 55.0% have a sepsis code.

## Checks on the test set

The dev and test sets have 3,425 notes.

- **Input limits:** no note is over a model's limit. For Mistral-7B, 1 note is over the study's cap of 16,384 tokens, so it reads a shortened version of that note.
- **Outcome sections:** each of the 390 dev notes has at least one section that can state the outcome. "Discharge Condition" is in 99.5% of them, "Discharge Disposition" in 98.7%, and "Discharge Diagnosis" in 95.4%.
- **Text removed:** the note version without these sections loses a median of 9.5% of its text. 7 dev notes (1.8%) lose over half.

## Questions for Phase III

**Copying or reading**

1. Do the models read the note, or copy the word?
2. Do scores fall when the outcome sections are removed?
3. Do models still find the 33.0% of sepsis notes that never say "sepsis"?
4. Do models beat a simple word search for each outcome?

**Summaries**

5. How much accuracy is lost when a model reads its own summary instead of the full note?
6. Which facts do the summaries drop most often?

**Patients and specialties**

7. Do missed cases differ by race, sex, age, or insurance?
8. Does the unknown-race group, with 16.1% of the deaths, hide a fairness gap?
9. Do scores depend on the specialty? Notes differ in length, layout, and outcome rate from one service to another.
