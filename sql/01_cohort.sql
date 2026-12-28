-- Step 4 part 1: adult stays with a discharge note, one row per stay.
-- Creates sepsis.stays_v1. Run once. CREATE TABLE fails if the table exists, so a derived
-- table is never overwritten. A change is saved as a new version (_v2).
-- The sepsis dataset must be in the US multi-region, like physionet-data.

CREATE TABLE sepsis.stays_v1 AS
WITH notes AS (
	-- Discharge summaries only ('DS'), not addenda. If a stay has more than one, keep the last.
	SELECT subject_id, hadm_id, note_id, text AS note_text
	FROM `physionet-data.mimiciv_note.discharge`
	WHERE note_type = 'DS'
		AND hadm_id IS NOT NULL
		AND TRIM(text) != ''
	QUALIFY ROW_NUMBER() OVER (
		PARTITION BY hadm_id ORDER BY charttime DESC, note_seq DESC, note_id DESC) = 1
)
SELECT
	a.subject_id,
	a.hadm_id,
	n.note_id,
	n.note_text,
	a.admittime,
	a.dischtime,
	a.edregtime,
	p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS age,
	p.gender AS sex,
	a.race,
	a.insurance,
	a.admission_type
FROM `physionet-data.mimiciv_3_1_hosp.admissions` AS a
JOIN `physionet-data.mimiciv_3_1_hosp.patients` AS p
	ON p.subject_id = a.subject_id
JOIN notes AS n
	ON n.hadm_id = a.hadm_id AND n.subject_id = a.subject_id
WHERE p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) >= 18;

-- CHECK (run on its own). stays must equal distinct_stays, and youngest must be 18 or more.
SELECT COUNT(*) AS stays, COUNT(DISTINCT hadm_id) AS distinct_stays,
	COUNT(DISTINCT subject_id) AS patients, MIN(age) AS youngest
FROM sepsis.stays_v1;

-- COUNTS for docs/cohort_definition.md (run on its own): one row per rule, in order.
SELECT 1 AS step, 'all hospital stays' AS rule, COUNT(*) AS stays
FROM `physionet-data.mimiciv_3_1_hosp.admissions`
UNION ALL
SELECT 2, 'has a discharge summary', COUNT(DISTINCT a.hadm_id)
FROM `physionet-data.mimiciv_3_1_hosp.admissions` AS a
JOIN `physionet-data.mimiciv_note.discharge` AS d
	ON d.hadm_id = a.hadm_id AND d.subject_id = a.subject_id
WHERE d.note_type = 'DS' AND TRIM(d.text) != ''
UNION ALL
SELECT 3, 'adult (18 or older)', COUNT(*) FROM sepsis.stays_v1
ORDER BY step;
