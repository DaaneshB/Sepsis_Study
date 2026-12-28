-- Step 4 part 5: one row per stay, with the note, the four labels, and the fairness groups.
-- Creates sepsis.cohort_v2. Run once, after 01 to 04. Later changes become cohort_v3.
-- cohort_v1 differs only in label_bsi. The header of 02 says why.
-- Column names match COHORT_COLUMNS in src/sepsis_eval/cohort/bigquery.py.

CREATE TABLE sepsis.cohort_v2 AS
SELECT
	s.hadm_id,
	s.subject_id,
	s.note_id,
	s.note_text,
	b.label_bsi,
	i.label_sepsis,
	i.label_septic_shock,
	d.label_death,
	b.label_bsi_any,
	b.culture_drawn,
	s.age,
	CASE WHEN s.age < 45 THEN '18-44' WHEN s.age < 65 THEN '45-64' ELSE '65+' END AS age_group,
	s.sex,
	s.race,
	s.insurance,
	s.admission_type,
	d.died_within_30d_after
FROM sepsis.stays_v1 AS s
JOIN sepsis.bsi_v2 AS b ON b.hadm_id = s.hadm_id
JOIN sepsis.icd_v1 AS i ON i.hadm_id = s.hadm_id
JOIN sepsis.death_v1 AS d ON d.hadm_id = s.hadm_id;

-- CHECK 1 (run on its own). stays, distinct_stays and expected_stays must be equal.
SELECT COUNT(*) AS stays, COUNT(DISTINCT hadm_id) AS distinct_stays,
	(SELECT COUNT(*) FROM sepsis.stays_v1) AS expected_stays,
	COUNT(DISTINCT subject_id) AS patients,
	SUM(label_bsi) AS bsi, SUM(label_sepsis) AS sepsis,
	SUM(label_septic_shock) AS septic_shock, SUM(label_death) AS died,
	COUNTIF(label_death = 1 AND label_sepsis = 1) AS died_with_sepsis,
	COUNTIF(label_death = 1 AND label_sepsis = 0) AS died_without_sepsis
FROM sepsis.cohort_v2;

-- CHECK 2 (run on its own): the same labels with one random stay per patient, to size the
-- test set. FARM_FINGERPRINT gives the same pick every time.
WITH one_stay AS (
	SELECT * FROM sepsis.cohort_v2
	QUALIFY ROW_NUMBER() OVER (
		PARTITION BY subject_id
		ORDER BY FARM_FINGERPRINT(CONCAT('2027:', CAST(hadm_id AS STRING))), hadm_id) = 1
)
SELECT COUNT(*) AS patients, SUM(label_bsi) AS bsi, SUM(label_sepsis) AS sepsis,
	SUM(label_septic_shock) AS septic_shock, SUM(label_death) AS died
FROM one_stay;
